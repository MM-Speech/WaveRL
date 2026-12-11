"""CPU-only, unchanged full/cropped DNSMOS and Silero measurements."""
import sys
import time
from collections import OrderedDict

import numpy as np
from step_grpo.audio.metrics import DNSMOS


def candidate_identity(candidate):
    # Audio paths include the microstep, unlike rank/candidate alone.
    return (candidate['rank'], candidate['candidate'], candidate['wav_path'])


def read_audio(candidate):
    import soundfile as sf
    if not candidate['text'].strip() or candidate['duration'] < 0.3:
        return None, None, 'empty generated text or audio shorter than 0.3 s'
    wav, sr = sf.read(candidate['wav_path'], dtype='float32', always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if not len(wav) or not np.isfinite(wav).all() or np.sqrt(np.mean(wav**2)) < 1e-5:
        return None, None, 'empty, nonfinite or silent waveform'
    return wav, sr, None


def measure_audio(wav, sr, vad, dnsmos):
    from step_grpo.audio.audio_activity import activity
    tick = time.time()
    boundaries = activity(wav, sr, vad)
    vad_seconds = time.time() - tick
    tick = time.time()
    mos = dnsmos.score(wav, sr)
    crop_mos = mos
    segments = boundaries['segments']
    if segments:
        left = max(0, int((segments[0]['start'] - 0.1) * sr))
        right = min(len(wav), int((segments[-1]['end'] + 0.1) * sr))
        if (right-left)/sr >= 0.7:
            crop_mos = dnsmos.score(wav[left:right], sr)
    return dict(activity=boundaries, dnsmos=mos, dnsmos_crop=crop_mos,
                time_vad_seconds=vad_seconds, time_dnsmos_seconds=time.time()-tick)


class AudioMetricWorker:
    """Owns only small CPU ONNX sessions; never constructs CUDA/TTS/ASR models."""
    def __init__(self, config):
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, config['vad_source'])
        from silero_vad import load_silero_vad
        self.vad = load_silero_vad(onnx=True)
        self.dnsmos = DNSMOS(config['dnsmos_model'])
        self.audio_cache = OrderedDict()

    def ready(self):
        import socket
        return dict(actor_type='audio_metrics_cpu', hostname=socket.gethostname(),
                    numpy_version=np.__version__, providers=self.dnsmos.session.get_providers())

    def score(self, candidate):
        wav, sr, error = read_audio(candidate)
        result = dict(identity=candidate_identity(candidate), invalid_reason=error)
        if error is None:
            result.update(measure_audio(wav, sr, self.vad, self.dnsmos))
        return result

    def _normalized(self, candidate, window):
        key = (candidate['wav_path'], window['left'], window['right'])
        if key not in self.audio_cache:
            wav, sr, error = read_audio(candidate)
            if error: raise ValueError(error)
            self.audio_cache[key] = self.dnsmos.prepare_audio(wav[window['left']:window['right']], sr)
        self.audio_cache.move_to_end(key)
        while len(self.audio_cache)>2:
            self.audio_cache.popitem(last=False)
        return self.audio_cache[key]

    def prepare(self, candidate):
        from step_grpo.audio.audio_activity import activity
        wav, sr, error = read_audio(candidate)
        result = dict(identity=candidate_identity(candidate), invalid_reason=error)
        if error: return result
        started = time.time()
        boundaries = activity(wav,sr,self.vad)
        result.update(activity=boundaries,time_vad_seconds=time.time()-started)
        windows = [dict(variant='full',left=0,right=len(wav))]
        segments = boundaries['segments']
        if segments:
            left=max(0,int((segments[0]['start']-.1)*sr))
            right=min(len(wav),int((segments[-1]['end']+.1)*sr))
            if (right-left)/sr >= .7:
                windows.append(dict(variant='crop',left=left,right=right))
        for window in windows:
            window['hops']=self.dnsmos.window_count(self._normalized(candidate,window))
        result['windows']=windows
        return result

    def score_windows(self, candidate, window, start, stop):
        tick=time.time()
        raw=self.dnsmos.raw_windows(self._normalized(candidate,window),start,stop)
        return dict(identity=candidate_identity(candidate),variant=window['variant'],start=start,stop=stop,
                    raw=raw,seconds=time.time()-tick)


def submit_audio_metrics(candidates, pool, group_size, window_chunk_size=0):
    """Small path-only tasks distribute long utterances without dropping windows."""
    import ray
    indices=[(c['rank']*group_size+c['candidate'])%len(pool) for c in candidates]
    if not window_chunk_size:
        return [pool[i].score.remote(c) for c,i in zip(candidates,indices)]
    if not isinstance(window_chunk_size,int) or isinstance(window_chunk_size,bool) or window_chunk_size<1:
        raise ValueError('DNSMOS window chunk size must be a positive integer')
    plans=ray.get([pool[i].prepare.remote(c) for c,i in zip(candidates,indices)],timeout=1800)
    output=[]
    for c,i,plan in zip(candidates,indices,plans):
        if tuple(plan['identity']) != candidate_identity(c):
            raise RuntimeError('Audio preparation belongs to another candidate')
        parts=[]
        for window in plan.get('windows',[]):
            for start in range(0,window['hops'],window_chunk_size):
                stop=min(start+window_chunk_size,window['hops'])
                parts.append(pool[(i+len(parts))%len(pool)].score_windows.remote(c,window,start,stop))
        output.append(dict(kind='window_chunks_v1',plan=plan,parts=parts))
    return output


def resolve_audio_metrics(future, candidate):
    import ray
    identity=candidate_identity(candidate)
    if not isinstance(future,dict):
        return ray.get(future,timeout=1800)
    if future.get('kind') != 'window_chunks_v1':
        raise ValueError('Unknown CPU audio result protocol')
    plan=future['plan']
    if tuple(plan['identity']) != identity:
        raise RuntimeError('CPU audio plan identity changed')
    if plan['invalid_reason']:
        return dict(identity=identity,invalid_reason=plan['invalid_reason'])
    parts=ray.get(future['parts'],timeout=1800)
    values={}; used=0
    for window in plan['windows']:
        rows=[r for r in parts if r['variant']==window['variant']]
        cursor=0
        for row in rows:
            if (tuple(row['identity'])!=identity or row['start']!=cursor or
                    row['stop']-row['start']!=len(row['raw'])):
                raise RuntimeError('Missing, duplicate or misaligned DNSMOS windows')
            cursor=row['stop'];used+=1
        if cursor!=window['hops']:
            raise RuntimeError('Incomplete DNSMOS window coverage')
        values[window['variant']]=DNSMOS.calibrate(np.concatenate([r['raw'] for r in rows],axis=0))
    if used!=len(parts):raise RuntimeError('Unexpected DNSMOS window parts')
    return dict(identity=identity,invalid_reason=None,activity=plan['activity'],
                time_vad_seconds=plan['time_vad_seconds'],time_dnsmos_seconds=sum(r['seconds'] for r in parts),
                dnsmos=values['full'],dnsmos_crop=values.get('crop',values['full']))
