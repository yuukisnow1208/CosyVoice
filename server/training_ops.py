"""Unified local training hub: CosyVoice3 fine-tune, GPT-SoVITS V5, VoxCPM2 LoRA."""
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

import engine_ops
import engines as ext

_NAME_RE = engine_ops._NAME_RE
_WINDOWS = engine_ops._WINDOWS
_CREATE_NO_WINDOW = engine_ops._CREATE_NO_WINDOW


def _clamp_float(raw, default, lo, hi):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        v = default
    if v != v:  # NaN
        v = default
    return max(lo, min(hi, v))


def _standalone_env() -> dict:
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8:replace'
    return env


def _cosy_env(root: str) -> dict:
    env = _standalone_env()
    paths = [root, os.path.join(root, 'third_party', 'Matcha-TTS')]
    env['PYTHONPATH'] = os.pathsep.join(paths)
    env['LOCAL_RANK'] = '0'
    env['RANK'] = '0'
    env['WORLD_SIZE'] = '1'
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['_CUDA_VISIBLE_DEVICES'] = '0'
    return env


def _cuda_ready(python: str, env: dict, cwd: str) -> bool:
    try:
        r = subprocess.run(
            [python, '-c', 'import torch,sys;sys.stdout.write("1" if torch.cuda.is_available() else "0")'],
            cwd=cwd if os.path.isdir(cwd) else None, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=_CREATE_NO_WINDOW, timeout=180,
        )
        return r.returncode == 0 and b'1' in r.stdout
    except Exception:  # noqa: BLE001
        return False


def _write_line(fh, text: str = '') -> None:
    fh.write(text + '\n')
    fh.flush()


class _StreamJob:
    """Shared cancellable streaming subprocess job bookkeeping."""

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
        if 'artifacts' in job and isinstance(job['artifacts'], dict):
            out['artifacts'] = dict(job['artifacts'])
        if out.get('log_path'):
            out['log'] = engine_ops._tail(out['log_path'], 4000)
        out.pop('log_path', None)
        return out

    def get(self, job_id=None):
        with self._lock:
            j = self._job
            if not j or (job_id and j.get('id') != job_id):
                return None
            return self._public(j)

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
            engine_ops.GsvTraining._kill(self, proc)
        return self.get(job_id)

    def _new_job(self, job_id: str, spec: dict, dry_run: bool) -> dict:
        job = {
            'id': job_id,
            'state': 'queued' if not dry_run else 'dry_run',
            'exp_name': spec['exp_name'],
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
            'paths': spec.get('paths', {}),
            'dataset': spec.get('dataset', {}),
            'plan': [
                {'id': s['id'], 'label': s['label'], 'cmd': s.get('cmd', []), 'env': sorted(s.get('env', {}).keys())}
                for s in spec['steps']
            ],
        }
        if dry_run:
            job['steps'] = [{'id': s['id'], 'label': s['label'], 'state': 'dry_run'} for s in spec['steps']]
        return job

    def _start_job(self, job_id: str, spec: dict, dry_run: bool) -> dict:
        job = self._new_job(job_id, spec, dry_run)
        with self._lock:
            existing = self._job
            if dry_run:
                if existing and existing.get('state') in ('queued', 'running'):
                    return self._public(job)
                self._job = job
                return self._public(job)
            if existing and existing.get('state') in ('queued', 'running'):
                raise RuntimeError('已有训练任务在运行，请先等待或取消')
            self._cancel.clear()
            self._job = job
        threading.Thread(target=self._run_wrapper, args=(spec, job_id), daemon=True).start()
        return self.get(job_id)

    def _run_wrapper(self, spec, job_id):
        raise NotImplementedError

    def _kill_proc(self, proc):
        engine_ops.GsvTraining._kill(self, proc)

    def _run_proc_stream(self, cmd, env, cwd, log_fh, on_line=None) -> int:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=_CREATE_NO_WINDOW,
            encoding='utf-8', errors='replace', bufsize=1,
        )
        with self._lock:
            self._proc = proc
        q = queue.Queue()

        def reader():
            try:
                for line in proc.stdout:
                    q.put(line)
            except Exception:  # noqa: BLE001
                pass
            finally:
                q.put(None)

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            while True:
                if self._cancel.is_set():
                    self._kill_proc(proc)
                    raise engine_ops._Cancelled()
                try:
                    line = q.get(timeout=0.25)
                except queue.Empty:
                    if proc.poll() is not None and not t.is_alive():
                        break
                    continue
                if line is None:
                    break
                log_fh.write(line)
                log_fh.flush()
                if on_line is not None:
                    try:
                        on_line(line.rstrip('\r\n'))
                    except Exception:  # noqa: BLE001
                        pass
            if self._cancel.is_set():
                self._kill_proc(proc)
                raise engine_ops._Cancelled()
            return proc.wait()
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            try:
                if proc.poll() is None:
                    self._kill_proc(proc)
            except Exception:  # noqa: BLE001
                pass


class VoxTraining(_StreamJob):
    def _build(self, body: dict) -> dict:
        cfg = ext.resolve_config('voxcpm')
        st = ext.status('voxcpm')
        dry_run = bool(body.get('dry_run'))
        if not st.get('installed') or st.get('needs_env'):
            raise ValueError('VoxCPM2 尚未安装完整，请先在下载管理安装模型与运行环境')
        python = cfg.get('python', '')
        src = cfg.get('src', '')
        models = cfg.get('models') or src
        if not python or not os.path.isfile(python):
            raise ValueError('缺少 VoxCPM2 运行环境')
        if not os.path.isfile(os.path.join(src, 'voxcpm', 'training', 'packers.py')):
            raise ValueError('VoxCPM2 训练脚本不完整，请重新安装引擎')
        if not os.path.isfile(os.path.join(models, 'config.json')):
            raise ValueError('VoxCPM2 模型文件不完整（缺少 config.json）')

        exp_name = str(body.get('exp_name') or '').strip().rstrip(' ')
        if not _NAME_RE.match(exp_name):
            raise ValueError('实验名称只能包含字母、数字、中文、下划线和短横线（1–40 个字符）')
        manifest = os.path.abspath(str(body.get('manifest') or '').strip())
        if not manifest or not os.path.isfile(manifest):
            raise ValueError('训练清单文件不存在')
        check = engine_ops.validate_vox_manifest(manifest)
        if not check['ok']:
            first = check['errors'][0] if check['errors'] else {'line': 0, 'message': '清单无有效样本'}
            raise ValueError('训练清单校验未通过：第 {} 行：{}'.format(first['line'], first['message']))
        if not dry_run and check['valid'] < 2:
            raise ValueError('训练至少需要 2 条有效音频')
        val_manifest = os.path.abspath(str(body.get('val_manifest') or '').strip()) if body.get('val_manifest') else ''
        if val_manifest:
            vcheck = engine_ops.validate_vox_manifest(val_manifest)
            if not vcheck['ok']:
                first = vcheck['errors'][0] if vcheck['errors'] else {'line': 0, 'message': '清单无有效样本'}
                raise ValueError('验证清单校验未通过：第 {} 行：{}'.format(first['line'], first['message']))

        steps = engine_ops._clamp_int(body.get('max_steps') or body.get('steps'), 1000, 1, 100000)
        batch = engine_ops._clamp_int(body.get('batch_size'), 1, 1, 32)
        grad_accum = engine_ops._clamp_int(body.get('grad_accum'), 4, 1, 64)
        lr = _clamp_float(body.get('lr') or body.get('learning_rate'), 1e-4, 1e-6, 1e-2)
        lora_rank = engine_ops._clamp_int(body.get('lora_rank'), 32, 1, 256)
        lora_alpha = engine_ops._clamp_int(body.get('lora_alpha'), lora_rank, 1, 512)
        save_interval = engine_ops._clamp_int(body.get('save_interval'), max(1, min(50, steps)), 1, steps)
        warmup = engine_ops._clamp_int(body.get('warmup_steps'), min(50, max(1, steps // 10)), 0, steps)
        log_interval = engine_ops._clamp_int(body.get('log_interval'), 5, 1, 1000)
        seed = engine_ops._clamp_int(body.get('seed'), 42, 0, 2 ** 31 - 1)

        job_id = uuid.uuid4().hex[:12]
        root = os.path.join(ext.user_dir(), 'training', 'voxcpm', f'{exp_name}-{job_id}')
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training', 'voxcpm_train.py')
        env = _standalone_env()
        env['_CUDA_VISIBLE_DEVICES'] = '0'
        cmd = [
            python, script,
            '--src', src, '--models', models,
            '--manifest', manifest,
            '--save-path', root,
            '--steps', str(steps), '--batch-size', str(batch),
            '--grad-accum', str(grad_accum), '--lr', f'{lr:g}',
            '--lora-rank', str(lora_rank), '--lora-alpha', str(lora_alpha),
            '--warmup-steps', str(warmup), '--save-interval', str(save_interval),
            '--log-interval', str(log_interval), '--seed', str(seed),
        ]
        if val_manifest:
            cmd += ['--val-manifest', val_manifest]
        return {
            'id': job_id,
            'exp_name': exp_name,
            'steps': [{'id': 'train', 'label': 'LoRA 微调', 'cmd': cmd, 'env': env}],
            'paths': {
                'exp_dir': root,
                'save_path': root,
                'latest': os.path.join(root, 'latest'),
                'log_dir': os.path.join(ext.user_dir(), 'logs'),
            },
            'dataset': {
                'valid_lines': check['valid'],
                'total_lines': check['total'],
                'invalid_lines': [],
                'missing_audio_lines': [],
                'errors': check['errors'][:5],
                'error_count': check['error_count'],
                'manifest': manifest,
                'val_manifest': val_manifest,
            },
            'params': {
                'manifest': manifest,
                'val_manifest': val_manifest,
                'exp_name': exp_name,
                'max_steps': steps,
                'batch_size': batch,
                'grad_accum': grad_accum,
                'lr': lr,
                'lora_rank': lora_rank,
                'lora_alpha': lora_alpha,
                'save_interval': save_interval,
                'warmup_steps': warmup,
                'seed': seed,
            },
            'python': python,
            'models': models,
            'log_dir': os.path.join(ext.user_dir(), 'logs'),
        }

    def start(self, body: dict) -> dict:
        body = body or {}
        dry_run = bool(body.get('dry_run'))
        spec = self._build(body)
        return self._start_job(spec['id'], spec, dry_run)

    def _run_wrapper(self, spec, job_id):
        self._run(spec, job_id)

    def _run(self, spec: dict, job_id: str):
        log_dir = spec['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(spec['paths']['exp_dir'], exist_ok=True)
        log_path = os.path.join(log_dir, f'voxcpm-train-{job_id}.log')
        try:
            with self._lock:
                self._job['log_path'] = log_path
                self._job['state'] = 'running'
                self._job['started_at'] = time.time()
            env = spec['steps'][0]['env']
            if not _cuda_ready(spec['python'], env, spec['models']):
                raise RuntimeError('未检测到可用 CUDA 显卡，VoxCPM2 微调需要 NVIDIA GPU')
            step = spec['steps'][0]
            with open(log_path, 'a', encoding='utf-8', errors='replace') as log_fh:
                _write_line(log_fh, f'=== VoxCPM2 LoRA 训练开始 · {spec["exp_name"]} ===')
                _write_line(log_fh, '$ ' + ' '.join(engine_ops._display_arg(a) for a in step['cmd']))

                def on_line(line):
                    if not line.startswith('@@'):
                        return
                    m = re.match(r'^@@(PROGRESS|STAGE|ERROR|META)@@\s*(.*)$', line)
                    if not m:
                        return
                    kind, val = m.group(1), m.group(2).strip()
                    if kind == 'PROGRESS' and '/' in val:
                        a, b = val.split('/', 1)
                        try:
                            frac = max(0.0, min(1.0, float(a) / max(1.0, float(b))))
                        except ValueError:
                            return
                        with self._lock:
                            self._job['progress'] = round(frac * 100)
                    elif kind == 'STAGE':
                        with self._lock:
                            self._job['stage'] = val

                with self._lock:
                    self._job['steps'][0]['state'] = 'running'
                    self._job['step_index'] = 0
                rc = self._run_proc_stream(step['cmd'], env, spec['models'], log_fh, on_line)
                if self._cancel.is_set():
                    raise engine_ops._Cancelled()
                if rc != 0:
                    raise RuntimeError(f'LoRA 微调失败（退出码 {rc}）')
                latest = spec['paths']['latest']
                if not (
                    os.path.isfile(os.path.join(latest, 'lora_config.json'))
                    and os.path.isfile(os.path.join(latest, 'lora_weights.safetensors'))
                ):
                    raise RuntimeError('训练结束但未找到 LoRA 产物（latest/lora_weights.safetensors）')
                with self._lock:
                    self._job['steps'][0]['state'] = 'done'
                    self._job['artifacts'] = {'lora': latest}
                    self._job['state'] = 'done'
                    self._job['progress'] = 100
                    self._job['finished_at'] = time.time()
                _write_line(log_fh, '\n=== 完成 ===')
        except engine_ops._Cancelled:
            with self._lock:
                self._job['state'] = 'cancelled'
                self._job['finished_at'] = time.time()
                for s in self._job['steps']:
                    if s['state'] == 'running':
                        s['state'] = 'cancelled'
        except Exception as e:  # noqa: BLE001
            msg = str(e)[:600] or e.__class__.__name__
            tail = engine_ops._tail(log_path, 1200)
            with self._lock:
                self._job['state'] = 'error'
                self._job['error'] = msg
                self._job['finished_at'] = time.time()
                self._job['log'] = tail


class CosyTraining(_StreamJob):
    def __init__(self, model_dir: str = '', root: str = '', python: str = ''):
        super().__init__()
        self.model_dir = model_dir or ''
        self.root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.python = python or sys.executable

    def _check_model_dir(self):
        md = self.model_dir
        if not md or not os.path.isdir(md):
            raise ValueError('CosyVoice3 模型目录不存在，请先安装模型')
        if not os.path.isfile(os.path.join(md, 'cosyvoice3.yaml')):
            raise ValueError('CosyVoice3 模型缺少 cosyvoice3.yaml')
        for label, name in (
            ('campplus.onnx', 'campplus.onnx'),
            ('speech_tokenizer_v3.onnx', 'speech_tokenizer_v3.onnx'),
            ('CosyVoice-BlankEN', 'CosyVoice-BlankEN'),
        ):
            if not os.path.exists(os.path.join(md, name)):
                raise ValueError(f'CosyVoice3 模型缺少 {label}')
        for label, name in (('llm.pt', 'llm.pt'), ('flow.pt', 'flow.pt'), ('hift.pt', 'hift.pt')):
            if not os.path.isfile(os.path.join(md, name)):
                raise ValueError(f'CosyVoice3 底模缺少 {label}')
        if not os.path.isfile(self.python):
            raise ValueError('缺少 CosyVoice3 训练运行环境')

    def _build(self, body: dict) -> dict:
        dry_run = bool(body.get('dry_run'))
        self._check_model_dir()
        exp_name = str(body.get('exp_name') or '').strip().rstrip(' ')
        if not _NAME_RE.match(exp_name):
            raise ValueError('实验名称只能包含字母、数字、中文、下划线和短横线（1–40 个字符）')
        list_path = os.path.abspath(str(body.get('list_path') or '').strip())
        wav_dir = os.path.abspath(str(body.get('wav_dir') or '').strip())
        if not list_path or not os.path.isfile(list_path):
            raise ValueError('训练清单文件不存在')
        if not wav_dir or not os.path.isdir(wav_dir):
            raise ValueError('音频目录不存在')
        valid, bad, missing = engine_ops._read_list(list_path, wav_dir)
        if valid <= 0:
            raise ValueError('训练清单中没有可用的行（格式：文件名|说话人|语种|文本）')
        if not dry_run and valid < 2:
            raise ValueError('训练至少需要 2 条有效音频')
        dups = engine_ops._duplicate_names(list_path, wav_dir)
        if dups:
            raise ValueError('训练清单里存在重名音频：{}'.format('、'.join(dups[:5])))

        raw_targets = body.get('targets')
        if isinstance(raw_targets, str):
            raw_targets = [x.strip() for x in raw_targets.split(',')]
        if not isinstance(raw_targets, (list, tuple)) or not raw_targets:
            raw_targets = ['llm', 'flow']
        allow = ['llm', 'flow', 'hifigan']
        targets = [t for t in allow if t in [str(x).strip().lower() for x in raw_targets]]
        if not targets:
            raise ValueError('请至少选择一个训练模块（LLM / Flow / HiFi-GAN）')
        if 'hifigan' in targets and not os.path.isdir(os.path.join(self.model_dir, 'CosyVoice-BlankEN')):
            raise ValueError('CosyVoice3 模型缺少 CosyVoice-BlankEN')

        epochs_llm = engine_ops._clamp_int(body.get('epochs_llm'), 5, 1, 200)
        epochs_flow = engine_ops._clamp_int(body.get('epochs_flow'), 5, 1, 200)
        epochs_hifigan = engine_ops._clamp_int(body.get('epochs_hifigan'), 2, 1, 200)
        lr = _clamp_float(body.get('lr'), 1e-5, 1e-7, 1e-2)
        accum = engine_ops._clamp_int(body.get('accum_grad'), 2, 1, 32)
        log_interval = engine_ops._clamp_int(body.get('log_interval'), 10, 1, 1000)
        use_amp = 1 if body.get('use_amp', True) else 0

        job_id = uuid.uuid4().hex[:12]
        exp_dir = os.path.join(ext.user_dir(), 'training', 'cosyvoice', f'{exp_name}-{job_id}')
        data_dir = os.path.join(exp_dir, 'data')
        tb_dir = os.path.join(exp_dir, 'tb')
        artifacts_dir = os.path.join(exp_dir, 'artifacts')
        train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training', 'cosyvoice_train.py')
        prep_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training', 'prepare_cosyvoice.py')
        env = _cosy_env(self.root)

        steps = [
            {
                'id': 'prepare',
                'label': '准备训练数据',
                'cmd': [
                    self.python, prep_script,
                    '--list', list_path, '--wav-dir', wav_dir,
                    '--model-dir', self.model_dir, '--out-dir', data_dir,
                ],
                'env': env,
            }
        ]
        target_labels = {'llm': 'LLM 微调', 'flow': 'Flow 微调', 'hifigan': 'HiFi-GAN 微调'}
        epochs_by = {'llm': epochs_llm, 'flow': epochs_flow, 'hifigan': epochs_hifigan}
        for t in targets:
            out_dir = os.path.join(exp_dir, 'out', t)
            cmd = [
                self.python, train_script,
                '--model', t,
                '--model-dir', self.model_dir,
                '--train-data', os.path.join(data_dir, 'data.list'),
                '--cv-data', os.path.join(data_dir, 'data.list'),
                '--out-dir', out_dir,
                '--tb-dir', os.path.join(tb_dir, t),
                '--epochs', str(epochs_by[t]),
                '--lr', f'{lr:g}',
                '--accum-grad', str(accum),
                '--log-interval', str(log_interval),
                '--use-amp', str(use_amp),
            ]
            steps.append({'id': f'train_{t}', 'label': target_labels[t], 'cmd': cmd, 'env': env})
        steps.append({
            'id': 'package',
            'label': '整理权重产物',
            'cmd': [],
            'env': {},
            'targets': targets,
        })

        step_list = []
        for s in steps:
            item = {'id': s['id'], 'label': s['label'], 'cmd': s['cmd'], 'env': s.get('env', {})}
            if s['id'] == 'package':
                item['targets'] = targets
            step_list.append(item)

        return {
            'id': job_id,
            'exp_name': exp_name,
            'targets': targets,
            'steps': step_list,
            'paths': {
                'exp_dir': exp_dir,
                'data_dir': data_dir,
                'out_dir': os.path.join(exp_dir, 'out'),
                'tb_dir': tb_dir,
                'artifacts_dir': artifacts_dir,
                'log_dir': os.path.join(ext.user_dir(), 'logs'),
            },
            'dataset': {
                'valid_lines': valid,
                'invalid_lines': bad,
                'missing_audio_lines': missing,
                'duplicate_names': dups,
                'list_path': list_path,
                'wav_dir': wav_dir,
            },
            'params': {
                'list_path': list_path,
                'wav_dir': wav_dir,
                'exp_name': exp_name,
                'targets': targets,
                'epochs_llm': epochs_llm,
                'epochs_flow': epochs_flow,
                'epochs_hifigan': epochs_hifigan,
                'lr': lr,
                'accum_grad': accum,
                'log_interval': log_interval,
                'base_llm': 'llm.pt',
            },
            'python': self.python,
            'root': self.root,
            'model_dir': self.model_dir,
            'log_dir': os.path.join(ext.user_dir(), 'logs'),
        }

    def start(self, body: dict) -> dict:
        body = body or {}
        dry_run = bool(body.get('dry_run'))
        spec = self._build(body)
        return self._start_job(spec['id'], spec, dry_run)

    def _run_wrapper(self, spec, job_id):
        self._run(spec, job_id)

    def _latest_checkpoint(self, out_dir: str, target: str) -> str:
        try:
            names = [n for n in os.listdir(out_dir) if n.endswith('.pt') and os.path.isfile(os.path.join(out_dir, n))]
        except OSError:
            return ''
        if not names:
            return ''
        whole = [n for n in names if n.startswith('epoch_') and n.endswith('_whole.pt')]
        pool = whole or [n for n in names if n.startswith('epoch_')] or names
        return max((os.path.join(out_dir, n) for n in pool), key=os.path.getmtime)

    def _package(self, spec: dict, log_fh) -> None:
        import torch

        art_dir = spec['paths']['artifacts_dir']
        os.makedirs(art_dir, exist_ok=True)
        artifacts = {}
        labels = {'llm': 'LLM', 'flow': 'Flow', 'hifigan': 'HiFi-GAN'}
        for t in spec['targets']:
            out_dir = os.path.join(spec['paths']['out_dir'], t)
            ckpt = self._latest_checkpoint(out_dir, t)
            if not ckpt:
                raise RuntimeError(f'{labels[t]} 训练未生成权重文件')
            sd = torch.load(ckpt, map_location='cpu', weights_only=False)
            if not isinstance(sd, dict):
                raise RuntimeError(f'{labels[t]} 权重文件格式异常')
            if t == 'hifigan':
                clean = {}
                for k, v in sd.items():
                    if torch.is_tensor(v) and str(k).startswith('generator.'):
                        clean[str(k)[len('generator.'):]] = v
                if not clean:
                    raise RuntimeError('HiFi-GAN 权重缺少 generator.* 参数')
                dest = os.path.join(art_dir, 'hift.pt')
                torch.save(clean, dest)
                artifacts['hifigan'] = dest
            else:
                clean = {str(k): v for k, v in sd.items() if torch.is_tensor(v)}
                if not clean:
                    raise RuntimeError(f'{labels[t]} 权重文件为空')
                dest = os.path.join(art_dir, f'{t}.pt')
                torch.save(clean, dest)
                artifacts[t] = dest
            _write_line(log_fh, f'[package] {labels[t]}: {os.path.basename(ckpt)} -> {dest} ({len(clean)} tensors)')
        with self._lock:
            self._job['artifacts'] = artifacts

    def _run(self, spec: dict, job_id: str):
        log_dir = spec['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(spec['paths']['exp_dir'], exist_ok=True)
        log_path = os.path.join(log_dir, f'cosyvoice-train-{job_id}.log')
        try:
            with self._lock:
                self._job['log_path'] = log_path
                self._job['state'] = 'running'
                self._job['started_at'] = time.time()
            env = spec['steps'][0]['env']
            if not _cuda_ready(spec['python'], env, spec['root']):
                raise RuntimeError('未检测到可用 CUDA 显卡，CosyVoice3 训练需要 NVIDIA GPU')
            steps = spec['steps']
            total = len(steps)
            with open(log_path, 'a', encoding='utf-8', errors='replace') as log_fh:
                _write_line(log_fh, f'=== CosyVoice3 训练开始 · {spec["exp_name"]} · {",".join(spec["targets"])} ===')
                for idx, step in enumerate(steps):
                    if self._cancel.is_set():
                        raise engine_ops._Cancelled()
                    with self._lock:
                        self._job['step_index'] = idx
                        self._job['steps'][idx]['state'] = 'running'
                        self._job['progress'] = round(idx * 100 / total)
                    _write_line(log_fh, f'\n--- [{idx + 1}/{total}] {step["label"]} ---')
                    if step.get('cmd'):
                        _write_line(log_fh, '$ ' + ' '.join(engine_ops._display_arg(a) for a in step['cmd']))

                        def on_line(line, idx=idx):
                            if not line.startswith('@@'):
                                return
                            m = re.match(r'^@@(PROGRESS|STAGE|ERROR|META)@@\s*(.*)$', line)
                            if not m:
                                return
                            kind, val = m.group(1), m.group(2).strip()
                            if kind == 'PROGRESS' and '/' in val:
                                a, b = val.split('/', 1)
                                try:
                                    frac = max(0.0, min(1.0, float(a) / max(1.0, float(b))))
                                except ValueError:
                                    return
                            elif kind == 'STAGE':
                                with self._lock:
                                    self._job['stage'] = val
                                return
                            else:
                                return
                            with self._lock:
                                self._job['progress'] = round((idx + frac) * 100 / total)

                        rc = self._run_proc_stream(step['cmd'], step.get('env', env), spec['root'], log_fh, on_line)
                        if self._cancel.is_set():
                            raise engine_ops._Cancelled()
                        if rc != 0:
                            raise RuntimeError(f'{step["label"]} 失败（退出码 {rc}）')
                    if step['id'] == 'prepare':
                        data_list = os.path.join(spec['paths']['data_dir'], 'data.list')
                        if not os.path.isfile(data_list):
                            raise RuntimeError('训练数据准备失败：未生成 data.list')
                    if step['id'] == 'package':
                        self._package(spec, log_fh)
                    if self._cancel.is_set():
                        raise engine_ops._Cancelled()
                    with self._lock:
                        self._job['steps'][idx]['state'] = 'done'
                        self._job['progress'] = round((idx + 1) * 100 / total)
                with self._lock:
                    artifacts = dict(self._job.get('artifacts') or {})
                    if not artifacts:
                        raise RuntimeError('训练结束但未生成权重产物')
                    self._job['state'] = 'done'
                    self._job['progress'] = 100
                    self._job['finished_at'] = time.time()
                _write_line(log_fh, '\n=== 完成 ===')
        except engine_ops._Cancelled:
            with self._lock:
                self._job['state'] = 'cancelled'
                self._job['finished_at'] = time.time()
                for s in self._job['steps']:
                    if s['state'] == 'running':
                        s['state'] = 'cancelled'
        except Exception as e:  # noqa: BLE001
            msg = str(e)[:600] or e.__class__.__name__
            tail = engine_ops._tail(log_path, 1200)
            with self._lock:
                self._job['state'] = 'error'
                self._job['error'] = msg
                self._job['finished_at'] = time.time()
                self._job['log'] = tail


# ---------------------------------------------------------------- training assets
_ASSET_ENGINES = ('cosyvoice', 'gsv5', 'voxcpm')
_ASSET_LOCK = threading.RLock()


def _asset_read(path: str, default):
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, type(default)) else default
    except Exception:  # noqa: BLE001
        return default


def _asset_write(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def assets_path() -> str:
    return os.path.join(ext.user_dir(), 'training', 'assets.json')


def active_state_path() -> str:
    return os.path.join(ext.user_dir(), 'training', 'active.json')


def _norm_path(path: str) -> str:
    if not path:
        return ''
    try:
        return os.path.normcase(os.path.abspath(path))
    except Exception:  # noqa: BLE001
        return os.path.normcase(path)


COSY_BASE_IDS = ('llm.pt', 'llm.rl.pt')


def asset_model_key(rec) -> str:
    """Which base model a training asset belongs to ('' when unknown)."""
    if not isinstance(rec, dict):
        return ''
    engine = str(rec.get('engine') or '')
    params = rec.get('params') if isinstance(rec.get('params'), dict) else {}
    if engine == 'cosyvoice':
        base = str(rec.get('base_llm') or params.get('base_llm') or 'llm.pt').strip()
        return base if base in COSY_BASE_IDS else 'llm.pt'
    if engine == 'gsv5':
        return str(rec.get('variant') or params.get('variant') or '').strip()
    if engine == 'voxcpm':
        return 'voxcpm2'
    return ''


def asset_from_job(engine: str, job: dict):
    if not isinstance(job, dict) or job.get('state') != 'done':
        return None
    engine = str(engine or '').strip()
    if engine not in _ASSET_ENGINES:
        return None
    arts = job.get('artifacts') if isinstance(job.get('artifacts'), dict) else {}
    files = {}
    if engine == 'cosyvoice':
        for key in ('llm', 'flow', 'hifigan'):
            val = arts.get(key) or (arts.get('hift') if key == 'hifigan' else '')
            if val:
                files[key] = str(val)
    elif engine == 'gsv5':
        for key in ('gpt', 'sovits'):
            if arts.get(key):
                files[key] = str(arts[key])
    elif engine == 'voxcpm':
        if arts.get('lora'):
            files['lora'] = str(arts['lora'])
    if not files:
        return None
    job_id = str(job.get('id') or '').strip()
    if not job_id:
        return None
    rec = {
        'id': job_id,
        'engine': engine,
        'name': str(job.get('exp_name') or job_id),
        'method': 'fine_tune' if engine == 'cosyvoice' else 'lora',
        'created_at': float(job.get('created_at') or 0.0),
        'finished_at': float(job.get('finished_at') or 0.0),
        'files': files,
        'targets': [t for t in ('llm', 'flow', 'hifigan') if t in files] if engine == 'cosyvoice' else [],
    }
    if engine == 'cosyvoice':
        params = job.get('params') if isinstance(job.get('params'), dict) else {}
        base = str(job.get('base_llm') or params.get('base_llm') or 'llm.pt')
        rec['base_llm'] = base if base in COSY_BASE_IDS else 'llm.pt'
    if engine == 'gsv5':
        params = job.get('params') if isinstance(job.get('params'), dict) else {}
        variant = str(job.get('variant') or params.get('variant') or '').strip()
        if variant:
            rec['variant'] = variant
    ds = job.get('dataset')
    if isinstance(ds, dict):
        keep = {}
        for key in ('valid_lines', 'invalid_lines', 'missing_audio_lines', 'duplicate_names'):
            if key in ds and not isinstance(ds[key], (list, dict)):
                keep[key] = ds[key]
        if keep:
            rec['dataset'] = keep
    params = job.get('params')
    if isinstance(params, dict):
        keep = {}
        for key in ('epochs_llm', 'epochs_flow', 'epochs_hifigan', 'max_steps', 'lora_rank', 'variant'):
            if params.get(key) is not None:
                keep[key] = params[key]
        if keep:
            rec['params'] = keep
    return rec


def _legacy_assets() -> list:
    root = os.path.join(ext.user_dir(), 'training')
    out = []
    cosy_root = os.path.join(root, 'cosyvoice')
    if os.path.isdir(cosy_root):
        for entry in os.listdir(cosy_root):
            exp_dir = os.path.join(cosy_root, entry)
            art_dir = os.path.join(exp_dir, 'artifacts')
            if not os.path.isdir(art_dir):
                continue
            files = {}
            for key, fname in (('llm', 'llm.pt'), ('flow', 'flow.pt'), ('hifigan', 'hift.pt')):
                fp = os.path.join(art_dir, fname)
                if os.path.isfile(fp):
                    files[key] = fp
            if not files:
                continue
            tail = entry.rsplit('-', 1)[-1]
            job_id = tail if re.fullmatch(r'[0-9a-f]{8,32}', tail) else hashlib.sha1(entry.encode('utf-8')).hexdigest()[:12]
            name = entry[:-(len(tail) + 1)] if tail != entry else entry
            out.append({
                'id': job_id,
                'engine': 'cosyvoice',
                'name': name or job_id,
                'method': 'fine_tune',
                'created_at': os.path.getmtime(exp_dir),
                'finished_at': os.path.getmtime(art_dir),
                'files': files,
                'targets': list(files.keys()),
                'base_llm': 'llm.pt',
                'legacy': True,
            })
    vox_root = os.path.join(root, 'voxcpm')
    if os.path.isdir(vox_root):
        for entry in os.listdir(vox_root):
            exp_dir = os.path.join(vox_root, entry)
            latest = os.path.join(exp_dir, 'latest')
            if not (os.path.isfile(os.path.join(latest, 'lora_config.json'))
                    and os.path.isfile(os.path.join(latest, 'lora_weights.safetensors'))):
                continue
            tail = entry.rsplit('-', 1)[-1]
            job_id = tail if re.fullmatch(r'[0-9a-f]{8,32}', tail) else hashlib.sha1(entry.encode('utf-8')).hexdigest()[:12]
            name = entry[:-(len(tail) + 1)] if tail != entry else entry
            out.append({
                'id': job_id,
                'engine': 'voxcpm',
                'name': name or job_id,
                'method': 'lora',
                'created_at': os.path.getmtime(exp_dir),
                'finished_at': os.path.getmtime(latest),
                'files': {'lora': latest},
                'targets': [],
                'legacy': True,
            })
    return out


def record_asset(engine: str, job: dict):
    rec = asset_from_job(engine, job)
    if not rec:
        return None
    with _ASSET_LOCK:
        path = assets_path()
        doc = _asset_read(path, {'schema': 1, 'assets': []})
        items = doc.get('assets') if isinstance(doc.get('assets'), list) else []
        items = [a for a in items if isinstance(a, dict) and a.get('id') != rec['id']]
        items.append(rec)
        doc = {'schema': 1, 'assets': items}
        _asset_write(path, doc)
    return rec


def _sync_legacy_locked(doc: dict, model_dir: str = '') -> dict:
    items = doc.get('assets') if isinstance(doc.get('assets'), list) else []
    items = [a for a in items if isinstance(a, dict)]
    known = {str(a.get('id')) for a in items}
    changed = False
    for rec in _legacy_assets():
        if rec['id'] not in known:
            items.append(rec)
            known.add(rec['id'])
            changed = True
    if model_dir and os.path.isdir(model_dir):
        for name in sorted(os.listdir(model_dir)):
            if not (name.startswith('llm.trained-') and name.endswith('.pt')):
                continue
            token = name[len('llm.trained-'):-len('.pt')]
            if not token:
                continue
            matched = False
            for rec in items:
                if rec.get('engine') != 'cosyvoice':
                    continue
                rid = str(rec.get('id') or '')
                if rid == token or rid.startswith(token) or (rid and token.startswith(rid[:8])):
                    matched = True
                    break
            if matched:
                continue
            rid = 'llm-' + token
            if rid in known:
                continue
            fp = os.path.join(model_dir, name)
            items.append({
                'id': rid,
                'engine': 'cosyvoice',
                'name': f'LLM 权重 {token}',
                'method': 'fine_tune',
                'created_at': os.path.getmtime(fp),
                'finished_at': os.path.getmtime(fp),
                'files': {'llm': fp},
                'targets': ['llm'],
                'base_llm': 'llm.pt',
                'legacy': True,
            })
            known.add(rid)
            changed = True
    if changed:
        doc = {'schema': 1, 'assets': items}
        _asset_write(assets_path(), doc)
    return {'schema': 1, 'assets': items}


def load_assets(model_dir: str = '') -> list:
    with _ASSET_LOCK:
        doc = _asset_read(assets_path(), {'schema': 1, 'assets': []})
        doc = _sync_legacy_locked(doc, model_dir)
        return [dict(a) for a in doc.get('assets', []) if isinstance(a, dict)]


def get_asset(engine: str, asset_id: str):
    aid = str(asset_id or '').strip()
    if not aid:
        return None
    for rec in load_assets():
        if rec.get('engine') == engine and str(rec.get('id')) == aid:
            return rec
    return None


def describe_asset(rec: dict, model_dir: str = '') -> dict:
    out = dict(rec)
    engine = out.get('engine')
    model_key = asset_model_key(out)
    out['model_key'] = model_key
    if engine == 'cosyvoice':
        out['base_llm'] = model_key
    elif engine == 'gsv5' and model_key:
        out['variant'] = model_key
    files = out.get('files') if isinstance(out.get('files'), dict) else {}
    missing = []
    available = []
    if engine == 'cosyvoice':
        targets = out.get('targets') if isinstance(out.get('targets'), list) and out.get('targets') else list(files.keys())
        targets = [t for t in ('llm', 'flow', 'hifigan') if t in targets]
        resolved = dict(files)
        for t in targets:
            fp = files.get(t) or ''
            ok = bool(fp) and os.path.isfile(fp)
            if t == 'llm' and not ok and model_dir:
                rid = str(out.get('id') or '')
                tok = rid[len('llm-'):] if rid.startswith('llm-') else rid[:8]
                cand = os.path.join(model_dir, f'llm.trained-{tok}.pt')
                if tok and os.path.isfile(cand):
                    ok = True
                    resolved[t] = cand
            if ok:
                available.append(t)
            else:
                missing.append(t)
        out['targets'] = targets
        out['missing'] = missing
        out['available_targets'] = available
        out['ready'] = bool(available) and not missing
        out['partial'] = bool(available) and bool(missing)
        out['resolved_files'] = resolved
    elif engine == 'gsv5':
        for key in ('gpt', 'sovits'):
            fp = files.get(key) or ''
            if fp and os.path.isfile(fp):
                available.append(key)
            else:
                missing.append(key)
        out['missing'] = missing
        out['available_targets'] = available
        out['ready'] = len(missing) == 0
        out['partial'] = bool(available) and bool(missing)
    elif engine == 'voxcpm':
        d = files.get('lora') or ''
        ok = (bool(d) and os.path.isfile(os.path.join(d, 'lora_config.json'))
              and os.path.isfile(os.path.join(d, 'lora_weights.safetensors')))
        if ok:
            available.append('lora')
        else:
            missing.append('lora')
        out['missing'] = missing
        out['available_targets'] = available
        out['ready'] = ok
        out['partial'] = False
    else:
        out['missing'] = []
        out['available_targets'] = []
        out['ready'] = False
        out['partial'] = False
    out.setdefault('targets', [])
    return out


def list_assets(engine: str = '', model_dir: str = '') -> list:
    items = load_assets(model_dir)
    if engine:
        items = [a for a in items if a.get('engine') == engine]
    out = [describe_asset(a, model_dir) for a in items]
    out.sort(key=lambda a: float(a.get('finished_at') or a.get('created_at') or 0.0), reverse=True)
    return out


def get_active_state(engine: str = '') -> dict:
    doc = _asset_read(active_state_path(), {})
    if engine:
        val = doc.get(engine)
        return dict(val) if isinstance(val, dict) else {}
    return {k: dict(v) for k, v in doc.items() if isinstance(v, dict)}


def set_active_state(engine: str, payload) -> None:
    with _ASSET_LOCK:
        doc = _asset_read(active_state_path(), {})
        if payload is None:
            doc.pop(engine, None)
        else:
            doc[engine] = dict(payload)
        _asset_write(active_state_path(), doc)


def sync_hub_assets(hub, model_dir: str = '') -> None:
    if hub is None:
        return
    try:
        for engine, mgr in getattr(hub, '_map', {}).items():
            job = mgr.get()
            if job and job.get('state') == 'done':
                record_asset(engine, job)
    except Exception:  # noqa: BLE001
        pass


def engines_meta() -> list:
    return [
        {'id': 'cosyvoice', 'name': 'CosyVoice3', 'training': True, 'method': 'fine_tune', 'reason': ''},
        {'id': 'gsv5', 'name': 'GPT-SoVITS V5', 'training': True, 'method': 'lora', 'reason': ''},
        {'id': 'voxcpm', 'name': 'VoxCPM2', 'training': True, 'method': 'lora', 'reason': ''},
        {'id': 'index25', 'name': 'IndexTTS-2.5', 'training': False, 'method': '', 'reason': '官方未提供微调脚本，仅支持推理'},
    ]


class TrainingHub:
    def __init__(self, model_dir: str = '', root: str = '', python: str = '', gsv=None):
        self.gsv = gsv or engine_ops.GsvTraining()
        self.vox = VoxTraining()
        self.cosy = CosyTraining(model_dir, root, python or sys.executable)
        self._map = {'gsv5': self.gsv, 'voxcpm': self.vox, 'cosyvoice': self.cosy}

    def _tag(self, engine: str, job):
        if job is None:
            return None
        out = dict(job)
        out['engine'] = engine
        return out

    def latest(self, engine: str):
        m = self._map.get(engine)
        if not m:
            return None
        job = m.get()
        if job and job.get('state') == 'done':
            record_asset(engine, job)
        return self._tag(engine, job)

    def get(self, job_id: str):
        for e, m in self._map.items():
            j = m.get(job_id)
            if j:
                if j.get('state') == 'done':
                    record_asset(e, j)
                return self._tag(e, j)
        return None

    def assets(self, engine: str = '', model_dir: str = '') -> list:
        sync_hub_assets(self, model_dir)
        return list_assets(engine, model_dir)

    def cancel(self, job_id: str):
        for e, m in self._map.items():
            j = m.get(job_id)
            if j:
                return self._tag(e, m.cancel(job_id))
        return None

    def active(self) -> list:
        out = []
        for e, m in self._map.items():
            j = m.get()
            if j and j.get('state') in ('queued', 'running'):
                out.append(self._tag(e, j))
        return out

    def start(self, engine: str, body: dict) -> dict:
        engine, body = self._guard(engine, body)
        return self._tag(engine, self._map[engine].start(body))

    def _guard(self, engine: str, body: dict):
        engine = str(engine or '').strip()
        if engine in ('index25', 'indextts'):
            raise ValueError('IndexTTS-2.5 官方未提供微调脚本，仅支持推理')
        if engine not in self._map:
            raise ValueError('不支持的训练引擎')
        body = body or {}
        if not body.get('dry_run'):
            busy = [a for a in self.active() if a.get('engine') != engine]
            if busy:
                raise RuntimeError('{} 正在训练，请先等待或停止后再开始新的训练'.format(busy[0].get('engine')))
        return engine, body

    def preflight(self, engine: str, body: dict) -> None:
        engine, body = self._guard(engine, body)
        self._map[engine]._build(body)
