"""Engine maintenance operations that run upstream scripts instead of the
inference worker:

* GPT-SoVITS V5 dataset preparation + GPT (s1) fine-tune + SoVITS V5 LoRA
  training, mirroring the upstream webui pipeline in a cancellable background
  job.
* VoxCPM2 LoRA training manifest (.jsonl) validation.

Nothing here starts on its own: a job only starts when the desktop app calls
POST /api/engines/gsv5/train, and the UI asks the user first.
"""
import json
import os
import re
import subprocess
import threading
import time
import uuid

import engines as ext

_NAME_RE = re.compile(r'^[\w\-\u4e00-\u9fff]{1,40}$', re.UNICODE)
_LANGS = {'zh', 'en', 'ja', 'ko', 'yue'}
_WINDOWS = os.name == 'nt'
_CREATE_NO_WINDOW = 0x08000000 if _WINDOWS else 0


def _clamp_int(raw, default, lo, hi):
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))


def validate_vox_manifest(path) -> dict:
    p = os.path.abspath(str(path or '').strip())
    if not p or not os.path.isfile(p):
        raise ValueError('清单文件不存在')
    base = os.path.dirname(p)
    total = 0
    valid = 0
    errors = []
    err_count = 0

    def fail(line_no, msg):
        nonlocal err_count
        err_count += 1
        if len(errors) < 20:
            errors.append({'line': line_no, 'message': msg})

    with open(p, encoding='utf-8-sig') as f:
        for line_no, raw in enumerate(f, 1):
            s = raw.strip()
            if not s:
                continue
            total += 1
            try:
                row = json.loads(s)
            except Exception:  # noqa: BLE001
                fail(line_no, '不是有效的 JSON')
                continue
            if not isinstance(row, dict):
                fail(line_no, '每行必须是 JSON 对象')
                continue
            ok = True
            text = str(row.get('text') or '').strip()
            audio = str(row.get('audio') or '').strip()
            if not text:
                fail(line_no, '缺少 text')
                ok = False
            if not audio:
                fail(line_no, '缺少 audio')
                ok = False
            elif not os.path.isfile(audio if os.path.isabs(audio) else os.path.join(base, audio)):
                fail(line_no, '音频不存在：' + audio)
                ok = False
            ref = str(row.get('ref_audio') or '').strip()
            if ref and not os.path.isfile(ref if os.path.isabs(ref) else os.path.join(base, ref)):
                fail(line_no, '参考音频不存在：' + ref)
                ok = False
            if ok:
                valid += 1
    return {
        'ok': total > 0 and valid == total,
        'total': total,
        'valid': valid,
        'errors': errors,
        'error_count': err_count,
    }


def _read_list(list_path: str, wav_dir: str) -> tuple:
    valid = 0
    bad = []
    missing = []
    with open(list_path, encoding='utf-8-sig') as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) != 4:
                bad.append(line_no)
                continue
            wav_name, _spk, lang, text = [x.strip() for x in parts]
            if not wav_name or not text or lang.lower() not in _LANGS:
                bad.append(line_no)
                continue
            base = os.path.basename(wav_name.replace('\\', '/'))
            if wav_dir and not os.path.isfile(os.path.join(wav_dir, base)):
                missing.append(line_no)
                continue
            valid += 1
    return valid, bad, missing


def _q(s: str) -> str:
    """Single-quoted YAML scalar (safe for Windows paths)."""
    return "'" + str(s).replace("'", "''") + "'"


def _s1_yaml(exp_name: str, epochs: int, batch: int, save_every: int,
             pretrained_s1: str, semantic_path: str, phoneme_path: str,
             gpt_dir: str, output_dir: str) -> str:
    return f"""train:
  seed: 1234
  epochs: {epochs}
  batch_size: {batch}
  save_every_n_epoch: {save_every}
  precision: 16-mixed
  gradient_clip: 1.0
  if_save_every_weights: true
  if_save_latest: true
  if_dpo: false
  half_weights_save_dir: {_q(gpt_dir)}
  exp_name: {_q(exp_name)}
optimizer:
  lr: 0.01
  lr_init: 0.00001
  lr_end: 0.0001
  warmup_steps: 2000
  decay_steps: 40000
data:
  max_eval_sample: 8
  max_sec: 54
  num_workers: 4
  pad_val: 1024
model:
  vocab_size: 1025
  phoneme_vocab_size: 732
  embedding_dim: 512
  hidden_dim: 512
  head: 16
  linear_units: 2048
  n_layer: 24
  dropout: 0
  EOS: 1024
  random_bert: 0
inference:
  top_k: 15
pretrained_s1: {_q(pretrained_s1)}
train_semantic_path: {_q(semantic_path)}
train_phoneme_path: {_q(phoneme_path)}
output_dir: {_q(output_dir)}
"""


def _s2_config(exp_name: str, version: str, epochs: int, batch: int, save_every: int,
               lora_rank: int, pretrained_s2g: str, exp_dir: str, save_dir: str) -> dict:
    src = ext.resolve_config('gsv5')['src']
    tpl = os.path.join(src, 'GPT_SoVITS', 'configs', 's2.json')
    with open(tpl, encoding='utf-8') as f:
        data = json.load(f)
    tr = data.setdefault('train', {})
    tr['batch_size'] = batch
    tr['epochs'] = epochs
    tr['text_low_lr_rate'] = 0.4
    tr['pretrained_s2G'] = pretrained_s2g
    tr['pretrained_s2D'] = ''
    tr['if_save_latest'] = True
    tr['if_save_every_weights'] = True
    tr['save_every_epoch'] = save_every
    tr['gpu_numbers'] = '0'
    tr['grad_ckpt'] = False
    tr['lora_rank'] = lora_rank
    tr.setdefault('fp16_run', True)
    data.setdefault('model', {})['version'] = version
    data.setdefault('data', {})['exp_dir'] = exp_dir
    data['s2_ckpt_dir'] = exp_dir
    data['save_weight_dir'] = save_dir
    data['name'] = exp_name
    data['version'] = version
    return data


class _Cancelled(Exception):
    pass


class GsvTraining:
    def __init__(self):
        self._lock = threading.RLock()
        self._job = None
        self._cancel = threading.Event()
        self._proc = None

    def _public(self, job):
        if not job:
            return None
        out = dict(job)
        out['steps'] = [dict(s) for s in job.get('steps', [])]
        if out.get('log_path'):
            out['log'] = _tail(out['log_path'], 4000)
        out.pop('log_path', None)
        return out

    def get(self, job_id=None):
        with self._lock:
            j = self._job
            if not j or (job_id and j.get('id') != job_id):
                return None
            return self._public(j)

    def start(self, body: dict) -> dict:
        body = body or {}
        dry_run = bool(body.get('dry_run'))
        spec = self._build(body)
        with self._lock:
            j = self._job
            if not dry_run and j and j.get('state') in ('queued', 'running'):
                raise RuntimeError('已有训练任务在运行，请先等待或取消')
            job = {
                'id': spec['id'],
                'state': 'dry_run' if dry_run else 'queued',
                'exp_name': spec['exp_name'],
                'variant': spec['variant'],
                'dry_run': dry_run,
                'step_index': 0,
                'steps': [{'id': s['id'], 'label': s['label'], 'state': 'pending'} for s in spec['steps']],
                'progress': 0,
                'params': spec['params'],
                'artifacts': {},
                'error': '',
                'log': '',
                'log_path': '',
                'created_at': time.time(),
                'started_at': 0.0,
                'finished_at': 0.0,
            }
            if dry_run:
                job['state'] = 'dry_run'
                job['steps'] = [
                    {'id': s['id'], 'label': s['label'], 'state': 'dry_run'} for s in spec['steps']
                ]
                job['plan'] = [
                    {'id': s['id'], 'label': s['label'], 'cmd': s['cmd'],
                     'env': sorted(s.get('env', {}).keys())}
                    for s in spec['steps']
                ]
                job['paths'] = spec['paths']
                job['dataset'] = spec['dataset']
                self._job = job
                return self._public(job)
            self._cancel.clear()
            self._job = job
        threading.Thread(target=self._run, args=(spec, job['id']), daemon=True).start()
        return self.get(job['id'])

    def cancel(self, job_id=None):
        with self._lock:
            j = self._job
            if not j or (job_id and j.get('id') != job_id):
                return None
            if j.get('state') not in ('queued', 'running'):
                return self._public(j)
            self._cancel.set()
            proc = self._proc
        if proc is not None and proc.poll() is None:
            self._kill(proc)
        return self.get(job_id)

    def _kill(self, proc):
        try:
            if _WINDOWS:
                subprocess.run(
                    ['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW, timeout=15,
                )
            else:
                proc.terminate()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def _build(self, body: dict) -> dict:
        cfg = ext.resolve_config('gsv5')
        st = ext.status('gsv5')
        if not body.get('dry_run') and (not st.get('installed') or st.get('needs_env')):
            raise ValueError('GPT-SoVITS V5 尚未安装完整，请先在下载管理安装模型与运行环境')
        src = cfg['src']
        python = cfg['python']
        exp_name = str(body.get('exp_name') or '').strip().rstrip(' ')
        if not _NAME_RE.match(exp_name):
            raise ValueError('实验名称只能包含字母、数字、中文、下划线和短横线（1–40 个字符）')
        list_path = os.path.abspath(str(body.get('list_path') or '').strip())
        wav_dir = os.path.abspath(str(body.get('wav_dir') or '').strip())
        if not list_path or not os.path.isfile(list_path):
            raise ValueError('训练清单文件不存在')
        if not wav_dir or not os.path.isdir(wav_dir):
            raise ValueError('音频目录不存在')
        valid, bad, missing = _read_list(list_path, wav_dir)
        if valid <= 0:
            raise ValueError('训练清单中没有可用的行（格式：文件名|说话人|语种|文本）')
        if not body.get('dry_run') and valid < 2:
            raise ValueError('训练至少需要 2 条有效音频')
        datasets = {
            'valid_lines': valid,
            'invalid_lines': bad,
            'missing_audio_lines': missing,
            'duplicate_names': _duplicate_names(list_path, wav_dir),
        }
        if datasets['duplicate_names']:
            raise ValueError('训练清单里存在重名音频：{}'.format('、'.join(datasets['duplicate_names'][:5])))

        variant = str(body.get('variant') or cfg.get('variant') or 'v5dev')
        if variant not in ('v5dev', 'v5turbo'):
            variant = 'v5dev'
        s1_epochs = _clamp_int(body.get('s1_epochs'), 8, 1, 100)
        s2_epochs = _clamp_int(body.get('s2_epochs'), 8, 1, 100)
        s1_batch = _clamp_int(body.get('s1_batch'), 4, 1, 64)
        s2_batch = _clamp_int(body.get('s2_batch'), 4, 1, 64)
        save_every = _clamp_int(body.get('save_every'), 1, 1, 50)
        lora_rank = _clamp_int(body.get('lora_rank'), 32, 4, 256)

        pre = os.path.join(src, 'GPT_SoVITS', 'pretrained_models')
        bert = os.path.join(pre, 'chinese-roberta-wwm-ext-large')
        hubert = os.path.join(pre, 'chinese-hubert-base')
        pretrained_s1 = os.path.join(pre, 's1v3.ckpt')
        pretrained_s2g = os.path.join(pre, 'gsv-v5-pretrained', 's2G{}.pth'.format(variant))
        for label, p in (('BERT', bert), ('HuBERT', hubert), ('s1 底模', pretrained_s1), ('V5 SoVITS 底模', pretrained_s2g)):
            if not os.path.exists(p):
                raise ValueError(f'缺少预训练文件：{label}（{p}）')
        if not os.path.isfile(python):
            raise ValueError('缺少 GPT-SoVITS 运行环境')

        exp_dir = os.path.join(src, 'logs', exp_name)
        sovits_dir = os.path.join(src, 'SoVITS_weights_' + variant)
        gpt_dir = os.path.join(src, 'GPT_weights_' + variant)
        semantic_path = os.path.join(exp_dir, '6-name2semantic.tsv')
        phoneme_path = os.path.join(exp_dir, '2-name2text.txt')
        tmp_s2 = os.path.join(exp_dir, 'tmp_s2.json')
        tmp_s1 = os.path.join(exp_dir, 'tmp_s1.yaml')
        s1_output = os.path.join(exp_dir, 'logs_s1_' + variant)

        env_base = os.environ.copy()
        env_base.pop('PYTHONHOME', None)
        env_base.pop('PYTHONPATH', None)
        env_base['PYTHONNOUSERSITE'] = '1'
        env_base['PYTHONUTF8'] = '1'
        env_base['PYTHONIOENCODING'] = 'utf-8:replace'
        env_base.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        env_base['is_half'] = 'True'
        env_base['_CUDA_VISIBLE_DEVICES'] = '0'

        def step_env(extra):
            e = dict(env_base)
            e.update({k: str(v) for k, v in extra.items()})
            return e

        common = {
            'inp_text': list_path,
            'inp_wav_dir': wav_dir,
            'exp_name': exp_name,
            'opt_dir': exp_dir,
            'i_part': '0',
            'all_parts': '1',
        }
        steps = [
            {
                'id': 'prepare_text', 'label': '文本与音素特征',
                'cmd': [python, '-s', 'GPT_SoVITS/prepare_datasets/1-get-text.py'],
                'env': step_env({**common, 'bert_pretrained_dir': bert}),
            },
            {
                'id': 'prepare_hubert', 'label': 'HuBERT 特征',
                'cmd': [python, '-s', 'GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py'],
                'env': step_env({**common, 'cnhubert_base_dir': hubert}),
            },
            {
                'id': 'prepare_semantic', 'label': '语义 Token',
                'cmd': [python, '-s', 'GPT_SoVITS/prepare_datasets/3-get-semantic.py'],
                'env': step_env({
                    'inp_text': list_path, 'exp_name': exp_name, 'opt_dir': exp_dir,
                    'i_part': '0', 'all_parts': '1',
                    'pretrained_s2G': pretrained_s2g,
                    's2config_path': 'GPT_SoVITS/configs/s2.json',
                }),
            },
            {
                'id': 'train_sovits', 'label': 'SoVITS LoRA 训练',
                'cmd': [python, '-s', 'GPT_SoVITS/s2_train_v3_lora.py', '--config', tmp_s2],
                'env': step_env({}),
            },
            {
                'id': 'train_gpt', 'label': 'GPT 模型训练',
                'cmd': [python, '-s', 'GPT_SoVITS/s1_train.py', '--config_file', tmp_s1],
                'env': step_env({'_CUDA_VISIBLE_DEVICES': '0', 'hz': '25hz'}),
            },
        ]
        s2_json = _s2_config(
            exp_name, variant, s2_epochs, s2_batch, save_every, lora_rank,
            pretrained_s2g, exp_dir, sovits_dir,
        )
        s1_text = _s1_yaml(
            exp_name, s1_epochs, s1_batch, save_every, pretrained_s1,
            semantic_path, phoneme_path, gpt_dir, s1_output,
        )
        return {
            'id': uuid.uuid4().hex[:12],
            'exp_name': exp_name,
            'variant': variant,
            'src': src,
            'python': python,
            'steps': steps,
            's2_json': s2_json,
            's1_text': s1_text,
            'tmp_s2': tmp_s2,
            'tmp_s1': tmp_s1,
            'exp_dir': exp_dir,
            'sovits_dir': sovits_dir,
            'gpt_dir': gpt_dir,
            'exp_name_for_artifact': exp_name,
            'paths': {
                'exp_dir': exp_dir,
                'sovits_dir': sovits_dir,
                'gpt_dir': gpt_dir,
                'semantic': semantic_path,
                'phoneme': phoneme_path,
                'log_dir': os.path.join(ext.user_dir(), 'logs'),
            },
            'dataset': datasets,
            'params': {
                'list_path': list_path,
                'wav_dir': wav_dir,
                'exp_name': exp_name,
                'variant': variant,
                's1_epochs': s1_epochs,
                's2_epochs': s2_epochs,
                's1_batch': s1_batch,
                's2_batch': s2_batch,
                'save_every': save_every,
                'lora_rank': lora_rank,
            },
            'env_base': env_base,
        }

    def _run(self, spec: dict, job_id: str):
        log_dir = os.path.join(ext.user_dir(), 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, 'gsv5-train-{}.log'.format(job_id))
        try:
            with self._lock:
                self._job['log_path'] = log_path
                self._job['state'] = 'running'
                self._job['started_at'] = time.time()
            os.makedirs(spec['exp_dir'], exist_ok=True)
            os.makedirs(spec['sovits_dir'], exist_ok=True)
            os.makedirs(spec['gpt_dir'], exist_ok=True)
            with open(spec['tmp_s2'], 'w', encoding='utf-8') as f:
                json.dump(spec['s2_json'], f, ensure_ascii=False, indent=2)
            with open(spec['tmp_s1'], 'w', encoding='utf-8') as f:
                f.write(spec['s1_text'])
            if not self._cuda_ready(spec['python'], spec['env_base']):
                raise RuntimeError('未检测到可用 CUDA 显卡，GPT-SoVITS 微调需要 NVIDIA GPU')
            before = {
                'sovits': _list_files(spec['sovits_dir']),
                'gpt': _list_files(spec['gpt_dir']),
            }
            steps = spec['steps']
            with open(log_path, 'a', encoding='utf-8', errors='replace') as log_fh:
                _log(log_fh, '=== GPT-SoVITS 训练开始 · {} · {} ==='.format(
                    spec['exp_name'], spec['variant']))
                total = len(steps)
                for idx, step in enumerate(steps):
                    if self._cancel.is_set():
                        raise _Cancelled()
                    with self._lock:
                        self._job['step_index'] = idx
                        self._job['steps'][idx]['state'] = 'running'
                        self._job['progress'] = round(idx * 100 / total)
                    _log(log_fh, '\n--- [{}] {} ---'.format(idx + 1, step['label']))
                    _log(log_fh, '$ ' + ' '.join(_display_arg(a) for a in step['cmd']))
                    rc = self._run_proc(step['cmd'], step['env'], spec['src'], log_fh)
                    if self._cancel.is_set():
                        raise _Cancelled()
                    if rc != 0:
                        raise RuntimeError('{} 失败（退出码 {}）'.format(step['label'], rc))
                    if step['id'] == 'prepare_text':
                        _merge_text(spec['exp_dir'])
                    elif step['id'] == 'prepare_semantic':
                        _merge_semantic(spec['exp_dir'])
                    with self._lock:
                        self._job['steps'][idx]['state'] = 'done'
                        self._job['progress'] = round((idx + 1) * 100 / total)
                gpt_file = _pick_artifact(spec['gpt_dir'], spec['exp_name'], before['gpt'])
                sovits_file = _pick_artifact(spec['sovits_dir'], spec['exp_name'], before['sovits'])
                with self._lock:
                    self._job['artifacts'] = {'gpt': gpt_file, 'sovits': sovits_file}
                    self._job['state'] = 'done'
                    self._job['progress'] = 100
                    self._job['finished_at'] = time.time()
                _log(log_fh, '\n=== 完成 ===')
        except _Cancelled:
            with self._lock:
                self._job['state'] = 'cancelled'
                self._job['finished_at'] = time.time()
                for s in self._job['steps']:
                    if s['state'] == 'running':
                        s['state'] = 'cancelled'
        except Exception as e:  # noqa: BLE001
            msg = str(e)[:600] or e.__class__.__name__
            tail = _tail(log_path, 1200)
            with self._lock:
                self._job['state'] = 'error'
                self._job['error'] = msg
                self._job['finished_at'] = time.time()
                self._job['log'] = tail
        finally:
            with self._lock:
                self._proc = None

    def _run_proc(self, cmd, env, cwd, log_fh) -> int:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=log_fh, stderr=subprocess.STDOUT, creationflags=_CREATE_NO_WINDOW,
        )
        with self._lock:
            self._proc = proc
        try:
            while True:
                if self._cancel.is_set():
                    self._kill(proc)
                    raise _Cancelled()
                rc = proc.poll()
                if rc is not None:
                    return rc
                time.sleep(0.4)
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None

    def _cuda_ready(self, python: str, env: dict) -> bool:
        try:
            r = subprocess.run(
                [python, '-c', 'import torch,sys;sys.stdout.write("1" if torch.cuda.is_available() else "0")'],
                cwd=ext.resolve_config('gsv5')['src'], env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW, timeout=180,
            )
            return r.returncode == 0 and b'1' in r.stdout
        except Exception:  # noqa: BLE001
            return False


def _duplicate_names(list_path: str, wav_dir: str) -> list:
    seen = set()
    dups = []
    with open(list_path, encoding='utf-8-sig') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split('|')
            if len(parts) != 4:
                continue
            name = os.path.basename(parts[0].strip().replace('\\', '/'))
            if not name:
                continue
            if name in seen and name not in dups:
                dups.append(name)
            seen.add(name)
    return dups


def _merge_text(exp_dir: str) -> None:
    shard = os.path.join(exp_dir, '2-name2text-0.txt')
    if not os.path.isfile(shard):
        raise RuntimeError('文本特征生成失败：缺少 2-name2text-0.txt')
    with open(shard, encoding='utf-8') as f:
        body = f.read().strip('\n')
    try:
        os.remove(shard)
    except OSError:
        pass
    if not body.strip():
        raise RuntimeError('文本特征为空，请检查训练清单的文本与语种')
    with open(os.path.join(exp_dir, '2-name2text.txt'), 'w', encoding='utf-8') as f:
        f.write(body + '\n')


def _merge_semantic(exp_dir: str) -> None:
    shard = os.path.join(exp_dir, '6-name2semantic-0.tsv')
    if not os.path.isfile(shard):
        raise RuntimeError('语义 Token 生成失败：缺少 6-name2semantic-0.tsv')
    with open(shard, encoding='utf-8') as f:
        body = f.read().strip('\n')
    try:
        os.remove(shard)
    except OSError:
        pass
    if not body.strip():
        raise RuntimeError('语义 Token 为空，请检查音频文件是否能被正常读取')
    with open(os.path.join(exp_dir, '6-name2semantic.tsv'), 'w', encoding='utf-8') as f:
        f.write('item_name\tsemantic_audio\n' + body + '\n')


def _list_files(dir_path: str) -> set:
    try:
        return {os.path.join(dir_path, n) for n in os.listdir(dir_path)
                if os.path.isfile(os.path.join(dir_path, n))}
    except OSError:
        return set()


def _pick_artifact(dir_path: str, exp_name: str, before: set) -> str:
    try:
        names = [
            os.path.join(dir_path, n) for n in os.listdir(dir_path)
            if n.startswith(exp_name) and os.path.isfile(os.path.join(dir_path, n))
        ]
    except OSError:
        return ''
    fresh = [p for p in names if p not in before]
    pool = fresh or names
    if not pool:
        return ''
    return max(pool, key=lambda p: os.path.getmtime(p))


def _display_arg(a: str) -> str:
    return '"{}"'.format(a) if ' ' in a else a


def _log(fh, text: str) -> None:
    fh.write(text + '\n')
    fh.flush()


def _tail(path: str, limit: int = 4000) -> str:
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode('utf-8', errors='replace').strip()
    except Exception:  # noqa: BLE001
        return ''
