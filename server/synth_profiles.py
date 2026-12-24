"""Per-engine synthesis profiles and pure text/parameter helpers.

Local engines fall into two families:

* ``sentence`` — the app splits the text, generates each sentence separately,
  trims/fades synthetic seams and inserts pauses (CosyVoice3, VoxCPM2).
* ``native`` — the worker receives the whole text and handles splitting and
  pauses internally (IndexTTS-2.5, GPT-SoVITS V5). App-level trimming, fades
  or silence insertion would land inside the model's own generation and hurt
  prosody, so none are applied.
"""
import re

SYNTH_PROFILES = {
    'cosyvoice': {
        'mode': 'sentence', 'trim_fade': True, 'heuristic_gap': True,
        'streaming': False, 'markup': True,
    },
    'index25': {
        'mode': 'native', 'trim_fade': False, 'heuristic_gap': False,
        'streaming': True, 'markup': False,
        'native_pause': {
            'param': 'interval_silence', 'scale': 1000.0,
            'min': 0.0, 'max': 2000.0, 'integer': True,
        },
    },
    'gsv5': {
        'mode': 'native', 'trim_fade': False, 'heuristic_gap': False,
        'streaming': True, 'markup': False,
        'native_pause': {
            'param': 'fragment_interval', 'scale': 1.0,
            'min': 0.0, 'max': 1.0, 'integer': False,
        },
    },
    'voxcpm': {
        'mode': 'sentence', 'trim_fade': True, 'heuristic_gap': True,
        'streaming': False, 'markup': False,
    },
    'volc': {'mode': 'cloud', 'trim_fade': False, 'heuristic_gap': False, 'streaming': False, 'markup': True},
    'ali': {'mode': 'cloud', 'trim_fade': False, 'heuristic_gap': False, 'streaming': False, 'markup': True},
    'minimax': {'mode': 'cloud', 'trim_fade': False, 'heuristic_gap': False, 'streaming': False, 'markup': False},
}

_DEFAULT_ENGINE = 'cosyvoice'


def get_synth_profile(engine_id: str) -> dict:
    return SYNTH_PROFILES.get(str(engine_id or '').strip().lower(),
                              SYNTH_PROFILES[_DEFAULT_ENGINE])


def is_native_long_text(engine_id: str) -> bool:
    return get_synth_profile(engine_id).get('mode') == 'native'


def is_worker_streaming(engine_id: str) -> bool:
    return bool(get_synth_profile(engine_id).get('streaming'))


def native_pause_params(engine_id: str, sentence_pause: float) -> dict:
    """Map an explicit unified pause (seconds) onto the engine's native knob.

    Only a positive explicit pause overrides the engine's own parameter;
    zero means "leave the engine's native setting as the user configured it".
    """
    rule = get_synth_profile(engine_id).get('native_pause')
    try:
        pause = float(sentence_pause or 0.0)
    except (TypeError, ValueError):
        pause = 0.0
    if not rule or pause <= 0:
        return {}
    val = pause * float(rule['scale'])
    val = max(float(rule['min']), min(float(rule['max']), val))
    if rule.get('integer'):
        val = int(round(val))
    else:
        val = round(val, 3)
    return {rule['param']: val}


# Every inline token any engine (local/volc/ali) treats as markup. Kept in sync
# with studio/electron/cloud/markup.ts. Angle tokens never match pronunciation
# annotations such as <词|zhong4> (no ASCII name), bracket tokens never match
# plain bracket text like [1] or [注].
_KNOWN_TOKENS = {
    '[breath]', '[quick_breath]', '[laughter]', '[sigh]', '[cough]', '[noise]',
    '[lipsmack]', '[clucking]', '[accent]', '[hissing]', '[vocalized-noise]', '[mn]',
    '<strong>', '</strong>', '<laughter>', '</laughter>',
    '[happy]', '[commanding]', '[indifferent]', '[excited]', '[pleading]',
    '[very low pitch]', '[bored]', '[reassuring]', '[low pitch]', '[sad]',
    '[sarcastic]', '[high pitch]', '[distressed]', '[laughing]', '[very high pitch]',
    '[angry]', '[crying]', '[very slow]', '[nervous]', '[disappointed]', '[slow]',
    '[fearful]', '[hopeless]', '[fast]', '[panicked]', '[desperate]', '[very fast]',
    '[surprised]', '[frustrated]', '[very quiet]', '[disgusted]', '[worried]',
    '[quiet]', '[curious]', '[embarrassed]', '[loud]', '[puzzled]', '[guilty]',
    '[very loud]', '[confident]', '[thoughtful]', '[whispering]', '[soft]',
    '[shouting]', '[muttering]', '[weak]', '[tired]', '[in pain]', '[panting]',
    '[trembling]', '[stammering]', '[sympathetic]', '[serious]', '[hurried]',
    '[laughs]', '[sighs]', '[chuckles]', '[pants]', '[giggles]', '[wheezing]',
    '[whimpers]', '[clears throat]', '[cries]', '[coughs]', '[sobs]', '[grunts]',
    '[wails]', '[groans]', '[screams]', '[sniffs]', '[scoffs]', '[sneezes]',
    '[inhales]', '[smacks lips]', '[inhales deeply]', '[clicks tongue]', '[gasps]',
    '[yawns]', '[exhales]', '[laughing hysterically]', '[exhales sharply]',
    '[swallows]', '[amazed]', '[deep and loud shouting]', '[like dracula]',
    '[scornful]', '[asmr]', '[mischievously]', '[empathetic]', '[whispers]',
    '[reluctantly]', '[very slowly]', '[gasp]', '[sighing]', '[snorts]',
    '<strong/>', '<laughter/>',
}

_TOKEN_RE = re.compile(r'\[[^\[\]\n]{1,40}\]|<[A-Za-z]+>|</[A-Za-z]+>|<[A-Za-z]+/>')


def sanitize_markup_for_engine(engine_id: str, text: str):
    """Strip inline markup the engine cannot use; return ``(text, ignored)``.

    CosyVoice3 keeps its markup untouched. Every other local model reads any
    token aloud, so all known markup is removed while ordinary bracket text
    and IndexTTS pronunciation annotations survive. ``ignored`` lists each
    removed token once, in order of first appearance.
    """
    if get_synth_profile(engine_id).get('markup'):
        return text, []
    if not text:
        return text, []
    ignored = []
    seen = set()
    out = []
    last = 0
    for m in _TOKEN_RE.finditer(text):
        token = m.group(0)
        if token not in _KNOWN_TOKENS:
            continue
        out.append(text[last:m.start()])
        last = m.end()
        if token not in seen:
            seen.add(token)
            ignored.append(token)
    if last == 0:
        return text, []
    out.append(text[last:])
    return ''.join(out), ignored


def read_exact(read, n: int, allow_eof: bool = False):
    """Read exactly ``n`` bytes from ``read(k)``; returns b'' on clean EOF."""
    buf = bytearray()
    while len(buf) < n:
        chunk = read(n - len(buf))
        if not chunk:
            if not buf and allow_eof:
                return b''
            raise EOFError('unexpected end of stream')
        buf.extend(chunk)
    return bytes(buf)


def iter_pcm_frames(read, chunk_size: int = 65536):
    """Yield PCM payloads from the worker's length-prefixed stream frames.

    Each frame is a 4-byte big-endian length followed by that many bytes; a
    zero length terminates the stream. Raises EOFError if the stream ends
    before the terminator (e.g. the worker crashed mid-generation).
    """
    while True:
        header = read_exact(read, 4, allow_eof=True)
        if not header:
            raise EOFError('stream ended before terminator')
        size = int.from_bytes(header, 'big')
        if size == 0:
            return
        remaining = size
        while remaining > 0:
            part = read(min(chunk_size, remaining))
            if not part:
                raise EOFError('stream ended before terminator')
            remaining -= len(part)
            yield part
