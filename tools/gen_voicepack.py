"""Generate the preset voice pack for CosyVoice Studio.

Bootstraps 15 preset voices from the two repo seed prompts using the RL model:
each voice is a generated sample (dialect / emotion / language instructed),
which then serves as its own clone prompt (prompt.wav + prompt_text).

Output: E:/CosyVoice3/studio/resources/voices/<id>/{prompt.wav, sample.wav, meta.json}
"""
import os
import sys
import json
import time

import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'Matcha-TTS'))

from cosyvoice.cli.cosyvoice import AutoModel

MODEL_DIR = os.path.join(ROOT, 'pretrained_models', 'Fun-CosyVoice3-0.5B')
OUT_DIR = 'E:/CosyVoice3/studio/resources/voices'

ZH_TEXT = '在声音的世界里，每一种音色都有自己的温度。今天，我想把这段话送给你，愿它像老朋友的问候一样，轻轻落在你的耳边。'
EN_TEXT = 'Every voice tells a story. This one carries the quiet confidence of a late night radio host, walking you through the city that never sleeps.'
JA_TEXT = 'コエ ノ セカイ デワ、タクサン ノ オモイ ガ コメラレテ イマス。コノ コエ ガ、アナタ ノ ヒル ニ、ヤサシク ハコバレマスヨウニ。'
EOP = '<|endofprompt|>'
SYS = 'You are a helpful assistant.'

SEEDS = {
    'zf': {'wav': os.path.join(ROOT, 'asset', 'zero_shot_prompt.wav'), 'text': '希望你以后能够做的比我还好呦。'},
    'em': {'wav': os.path.join(ROOT, 'asset', 'cross_lingual_prompt.wav'), 'text': ''},
}

# id -> spec; mode: zero_shot | cross_lingual | instruct2
VOICES = [
    # hot
    dict(id='yue', name='阿悦', tags=['粤语', '女', '温柔'], hue=24, art='bars', cat='hot', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请用广东话表达。', plays='2.3万'),
    dict(id='ci', name='磁器', tags=['中文', '男', '磁力'], hue=16, art='rings', cat='hot', mode='cross_lingual', seed='em', text=ZH_TEXT, plays='1.8万'),
    dict(id='xl', name='晓岚', tags=['中文', '女', '新闻'], hue=262, art='petals', cat='hot', mode='zero_shot', seed='zf', text=ZH_TEXT, plays='1.5万'),
    dict(id='ds', name='大山', tags=['东北', '男', '幽默'], hue=206, art='dots', cat='hot', mode='instruct2', seed='em', text=ZH_TEXT, instruct='请用东北话表达。', plays='1.2万'),
    dict(id='ss', name='苏苏', tags=['中文', '女', '元气'], hue=340, art='sunburst', cat='hot', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请非常开心地说这句话。', plays='1.1万'),
    dict(id='yj', name='云杰', tags=['中文', '男', '青年'], hue=150, art='zigzag', cat='hot', mode='cross_lingual', seed='em', text=ZH_TEXT, plays='0.9万'),
    # dialect
    dict(id='ym', name='幺妹', tags=['四川', '女', '泼辣'], hue=8, art='petals', cat='dialect', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请用四川话表达。', plays='8642'),
    dict(id='hj', name='沪上阿姐', tags=['上海', '女', '干练'], hue=196, art='rings', cat='dialect', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请用上海话表达。', plays='5210'),
    dict(id='hf', name='海风', tags=['闽南', '男', '醇厚'], hue=174, art='bars', cat='dialect', mode='instruct2', seed='em', text=ZH_TEXT, instruct='请用闽南话表达。', plays='4380'),
    dict(id='jm', name='津门大姨', tags=['天津', '女', '爽利'], hue=44, art='dots', cat='dialect', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请用天津话表达。', plays='3960'),
    # lang
    dict(id='em2', name='Emma', tags=['英语', '女', '纪录片'], hue=268, art='sunburst', cat='lang', mode='cross_lingual', seed='zf', text=EN_TEXT, plays='6.1万'),
    dict(id='ht', name='翔太', tags=['日语', '男', '少年'], hue=224, art='zigzag', cat='lang', mode='cross_lingual', seed='em', text=JA_TEXT, plays='2.7万'),
    # emo
    dict(id='kg', name='开心果', tags=['中文', '女', '开心'], hue=36, art='bars', cat='emo', mode='instruct2', seed='zf', text=ZH_TEXT, instruct='请非常开心地说一句话。', plays='9860'),
    dict(id='sy', name='深夜电台', tags=['中文', '男', '耳语'], hue=280, art='dots', cat='emo', mode='instruct2', seed='em', text=ZH_TEXT, instruct='Please say a sentence in a very soft voice and as slowly as possible.', plays='1.6万'),
    dict(id='hyd', name='火药桶', tags=['中文', '男', '生气'], hue=4, art='rings', cat='emo', mode='instruct2', seed='em', text=ZH_TEXT, instruct='请非常生气地说这句话。', plays='7420'),
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print('loading model (base weights)...', flush=True)
    t0 = time.time()
    model = AutoModel(model_dir=MODEL_DIR)
    rl_path = os.path.join(MODEL_DIR, 'llm.rl.pt')
    print('swapping in RL weights: {}'.format(rl_path), flush=True)
    model.model.llm.load_state_dict(
        torch.load(rl_path, map_location=model.model.device, weights_only=True), strict=True)
    model.model.llm.to(model.model.device).eval()
    print('model ready in {:.0f}s'.format(time.time() - t0), flush=True)

    index = []
    for spec in VOICES:
        vdir = os.path.join(OUT_DIR, spec['id'])
        meta_path = os.path.join(vdir, 'meta.json')
        if os.path.isfile(meta_path) and os.path.isfile(os.path.join(vdir, 'prompt.wav')) \
                and os.environ.get('FORCE') != '1':
            print('[{}] {} (skip, exists)'.format(spec['id'], spec['name']), flush=True)
            index.append({'id': spec['id'], 'name': spec['name'], 'cat': spec['cat']})
            continue
        os.makedirs(vdir, exist_ok=True)
        seed = SEEDS[spec['seed']]
        print('[{}] {} ...'.format(spec['id'], spec['name']), flush=True)
        chunks = []
        if spec['mode'] == 'zero_shot':
            prompt_text = '{}{}{}'.format(SYS, EOP, seed['text'])
            gen = model.inference_zero_shot(spec['text'], prompt_text, seed['wav'], stream=False, speed=1.0)
        elif spec['mode'] == 'cross_lingual':
            tts = '{}{}{}'.format(SYS, EOP, spec['text'])
            gen = model.inference_cross_lingual(tts, seed['wav'], stream=False, speed=1.0)
        else:
            instruct = '{} {}{}'.format(SYS, spec['instruct'], EOP)
            gen = model.inference_instruct2(spec['text'], instruct, seed['wav'], stream=False, speed=1.0)
        for out in gen:
            chunks.append(out['tts_speech'])
        speech = torch.cat(chunks, dim=1)
        torchaudio.save(os.path.join(vdir, 'sample.wav'), speech, model.sample_rate)
        torchaudio.save(os.path.join(vdir, 'prompt.wav'), speech, model.sample_rate)
        dur = speech.shape[1] / model.sample_rate
        meta = {
            'id': spec['id'], 'name': spec['name'], 'tags': spec['tags'],
            'hue': spec['hue'], 'art': spec['art'], 'cat': spec['cat'],
            'mode': spec['mode'],
            'instruct': spec.get('instruct', ''),
            'prompt_text': spec['text'],
            'sample_rate': model.sample_rate,
            'duration': round(dur, 2),
            'plays': spec['plays'],
            'source': 'preset',
            'created_at': int(time.time()),
        }
        with open(os.path.join(vdir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        index.append({'id': spec['id'], 'name': spec['name'], 'cat': spec['cat']})
        print('  -> {:.1f}s audio, rtf ok'.format(dur), flush=True)

    with open(os.path.join(OUT_DIR, 'index.json'), 'w', encoding='utf-8') as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    print('DONE: {} voices -> {}'.format(len(index), OUT_DIR), flush=True)


if __name__ == '__main__':
    main()
