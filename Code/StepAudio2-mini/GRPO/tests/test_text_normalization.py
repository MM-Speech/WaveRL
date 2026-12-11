import importlib.util
import json
from pathlib import Path
import unittest
from step_grpo.audio.text_normalization import normalized_wer


class NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import transformers
        file = Path(transformers.__file__).parent / "models/whisper/english_normalizer.py"
        spec = importlib.util.spec_from_file_location("official_whisper_numbers", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.numbers = module.EnglishNumberNormalizer()

    def test_equivalent_forms(self):
        pairs = [
            ("1，2，3", "一，二，三"),
            ("1,2,3", "一二三"),
            ("今天有12个人", "今天有十二个人"),
            ("一百零二", "102"),
            ("两百", "200"),
            ("第3个", "第三个"),
            ("2026年", "二零二六年"),
            ("负1.5度", "负一点五度"),
            ("百分之三", "3%"),
            ("壹贰叁", "123"),
            ("“你好！”", '"你好"'),
            ("你好\\n世界", "你好 世界"),
            ("\\u4f60\\u597d", "你好"),
            ('\\"Hello\\"', "Hello"),
            ("clean-ups", "cleanups"),
            ("fast-growing plants", "fast growing plants"),
            ("I have 2 cats", "I have two cats"),
            ("你好，world！", "你好 world"),
        ]
        for ref, hyp in pairs:
            with self.subTest(ref=ref, hyp=hyp):
                self.assertEqual(normalized_wer(ref, hyp, self.numbers)["wer"], 0)

    def test_real_errors_are_preserved(self):
        for ref, hyp in [
            ("一二三", "一二四"),
            ("负五", "五"),
            ("2 cats", "3 cats"),
            ("不要去", "要去"),
            ("你好", "再见"),
        ]:
            with self.subTest(ref=ref, hyp=hyp):
                self.assertGreater(normalized_wer(ref, hyp, self.numbers)["wer"], 0)

    def test_english_number_forms(self):
        for ref, hyp in [
            ("1, 2, 3", "one, two, three"),
            ("23 cats", "twenty-three cats"),
            ("3.5 degrees", "three point five degrees"),
            ("the 1st person", "the first person"),
            ("2026", "twenty twenty six"),
            ("I have 2,000 cats", "I have two thousand cats"),
            ("It costs $2", "It costs two dollars"),
            ("1", "one"),
            ("2", "two"),
            ("3", "three"),
            (
                "O... k... 8... 7... 6... 5... 4... 3... 2... 1...",
                "O K eight seven six five four three two one.",
            ),
            ("I'm happy", "I am happy"),
            ("Don't stop", "do not stop"),
            ("You're fine", "you are fine"),
            ("We've done it", "we have done it"),
            ("John's cat", "Johns cat"),
            ("It's been raining", "it has been raining"),
        ]:
            with self.subTest(ref=ref, hyp=hyp):
                self.assertEqual(normalized_wer(ref, hyp, self.numbers, language="en")["wer"], 0)

    def test_content_in_parentheses_is_not_removed(self):
        self.assertGreater(normalized_wer("say (hello)", "say", self.numbers)["wer"], 0)


    def test_basic_punctuation_without_markdown_parsing(self):
        self.assertEqual(normalized_wer('**Hello**, world!', 'hello world', self.numbers)['wer'], 0)
        for displayed, without_content in [
            ('1. Hello', 'hello'),
            ('```python\nprint hello\n```', 'print hello'),
            ('[hello](https://example.org)', 'hello'),
            ('<?php\necho hello;\n?>', 'hello'),
        ]:
            for ref, hyp in [(displayed, without_content), (without_content, displayed)]:
                with self.subTest(ref=ref, hyp=hyp):
                    self.assertGreater(normalized_wer(ref, hyp, self.numbers)['wer'], 0)

    def test_unfenced_php_body_is_not_deleted(self):
        from step_grpo.audio.text_normalization import surface
        text = '<?php\n$s = 5;\necho number_format($s, 2);\n?>'
        self.assertIn('number_format', surface(text))
        self.assertGreater(normalized_wer(text, '', self.numbers)['wer'], 0)

    def test_percent_and_content_remain_meaningful(self):
        for ref, hyp in [('3%', 'three percent'), ('$2', 'two dollars'), ('-3.5', 'minus three point five')]:
            self.assertEqual(normalized_wer(ref, hyp, self.numbers)['wer'], 0)
        for ref, hyp in [('3%', 'three'), ('$2', 'two'), ('do not go', 'do go')]:
            self.assertGreater(normalized_wer(ref, hyp, self.numbers)['wer'], 0)


if __name__ == "__main__":
    unittest.main()
