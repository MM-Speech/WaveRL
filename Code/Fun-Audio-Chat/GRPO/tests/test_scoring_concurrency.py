"""Parallel scoring must preserve validity, candidate identity and judge batching."""
from collections import OrderedDict
import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from fac_grpo.audio.audio_metrics import measure_audio, read_audio, resolve_audio_metrics, candidate_identity
from fac_grpo.audio.metrics import DNSMOS
from fac_grpo.rewards.text_judge import QwenTextJudge


class FakeJudge(QwenTextJudge):
    def __init__(self):
        self.cfg = {'revision':'test','batch_size':2,'cache_size':2}
        self.cache = OrderedDict()
        self.calls = self.cache_hits = 0
        self.batches = []

    def _score_batch(self, items):
        self.batches.append(items)
        if any(a=='invalid-response' for q,a in items):
            raise RuntimeError('Injected generation failure')
        self.calls += len(items)
        return [dict(status='ok',score=4,reason='Checked.',raw_response='<reason>Checked.</reason><score>4</score>',
                     batch_signature=repr(items)) for _ in items]


def rows():
    return [dict(rank=0,candidate=i,text=f'answer {i}',instruction_text=f'question {i}',
                 valid=True,duration=2.,wav_path=f'/micro1/{i}.wav') for i in range(4)]


class TestScoringConcurrency(unittest.TestCase):
    def test_same_candidates_preserve_batches_and_scores(self):
        a,b=FakeJudge(),FakeJudge()
        expected=a.score_many(rows())
        b.begin_speculative(rows())
        actual=b.finish_speculative(rows())
        self.assertTrue(actual['speculation_reused'])
        self.assertEqual(a.batches,b.batches)
        for x,y in zip(expected,actual['judgments']):
            self.assertEqual({k:v for k,v in x.items() if k!='seconds'},
                             {k:v for k,v in y.items() if k!='seconds'})

    def test_invalid_audio_restores_cache_and_original_valid_batches(self):
        a,b=FakeJudge(),FakeJudge()
        warm=rows()[:1]
        a.score_many(warm); b.score_many(warm)
        final=rows(); final[1]['valid']=False
        expected=a.score_many(final)
        b.begin_speculative(rows())
        actual=b.finish_speculative(final)
        self.assertFalse(actual['speculation_reused'])
        self.assertEqual(a.cache,b.cache)
        self.assertEqual((a.calls,a.cache_hits),(b.calls,b.cache_hits))
        for x,y in zip(expected,actual['judgments']):
            self.assertEqual({k:v for k,v in x.items() if k!='seconds'},
                             {k:v for k,v in y.items() if k!='seconds'})

    def test_speculative_invalid_error_cannot_abort_valid_candidates(self):
        r=rows(); r[0]['text']='invalid-response'
        judge=FakeJudge(); judge.begin_speculative(r)
        r[0]['valid']=False
        result=judge.finish_speculative(r)
        self.assertEqual(result['judgments'][0]['status'],'skipped_invalid')
        self.assertTrue(all(x['status']=='ok' for x in result['judgments'][1:]))

    def test_valid_judge_error_is_never_hidden(self):
        r=rows(); r[0]['text']='invalid-response'
        judge=FakeJudge(); judge.begin_speculative(r)
        with self.assertRaisesRegex(RuntimeError,'Injected generation'):
            judge.finish_speculative(r)
        self.assertIsNone(judge._speculation)

    def test_misordered_or_overlapping_microbatch_is_rejected(self):
        judge=FakeJudge(); judge.begin_speculative(rows())
        with self.assertRaises(RuntimeError): judge.begin_speculative(rows())
        with self.assertRaises(ValueError): judge.finish_speculative(list(reversed(rows())))

    def test_metrics_preserve_full_and_crop_inputs(self):
        wav=np.arange(64000,dtype=np.float32)/64000
        calls=[]
        def score(audio,sr):
            calls.append(audio.copy())
            return {'ovrl':float(audio.mean())}
        boundary={'segments':[{'start':1.,'end':3.}]}
        with patch('fac_grpo.audio.audio_activity.activity',return_value=boundary):
            result=measure_audio(wav,16000,object(),SimpleNamespace(score=score))
        np.testing.assert_array_equal(calls[0],wav)
        np.testing.assert_array_equal(calls[1],wav[int(.9*16000):int(3.1*16000)])
        self.assertEqual(result['activity'],boundary)
        self.assertEqual(result['dnsmos_crop']['ovrl'],float(calls[1].mean()))

    def test_invalid_waveform_is_rejected_before_metrics(self):
        for waveform in (np.zeros(160),np.full(160,np.nan),np.empty(0)):
            with patch('soundfile.read',return_value=(waveform,16000)):
                self.assertEqual(read_audio(rows()[0])[2],'empty, nonfinite or silent waveform')

    def test_window_join_preserves_calibration_and_rejects_missing_windows(self):
        c=rows()[0];identity=candidate_identity(c)
        raw=np.arange(15,dtype=np.float32).reshape(5,3)/10
        parts=[dict(identity=identity,variant='full',start=0,stop=3,raw=raw[:3],seconds=1),
               dict(identity=identity,variant='full',start=3,stop=5,raw=raw[3:],seconds=1)]
        future=dict(kind='window_chunks_v1',parts=parts,plan=dict(identity=identity,invalid_reason=None,
                    activity={'segments':[]},time_vad_seconds=0,windows=[dict(variant='full',hops=5)]))
        with patch('ray.get',side_effect=lambda x,**kw:x):
            result=resolve_audio_metrics(future,c)
            self.assertEqual(result['dnsmos'],DNSMOS.calibrate(raw))
            self.assertEqual(result['dnsmos'],result['dnsmos_crop'])
            for bad in (parts[:1],parts+parts[:1],list(reversed(parts))):
                with self.assertRaises(RuntimeError):resolve_audio_metrics(dict(future,parts=bad),c)

    def test_window_ranges_match_the_original_serial_score(self):
        model=DNSMOS.__new__(DNSMOS)
        model.session=SimpleNamespace(run=lambda _,feed:[np.array([[feed['input_1'].mean(),2.,3.]],dtype=np.float32)])
        wav=np.arange(16000*14,dtype=np.float32)/(16000*14)
        audio=model.prepare_audio(wav,16000);hops=model.window_count(audio)
        serial=model.score(wav,16000)
        chunked=np.concatenate([model.raw_windows(audio,i,min(i+2,hops)) for i in range(0,hops,2)])
        self.assertEqual(serial,model.calibrate(chunked))


if __name__=='__main__': unittest.main()
