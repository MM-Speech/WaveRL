"""All c_x variants share one student prompt without leaking teacher instructions."""
import unittest
from fac_grpo.rewards.conditions import student_prompt_name,student_system_prompt,teacher_instruction
from utils.constant import DEFAULT_S2M_PROMPT,SPOKEN_S2M_PROMPT

class StudentPromptTests(unittest.TestCase):
    def test_official_spoken_prompt_has_no_detail_expansion_appendix(self):
        expected = DEFAULT_S2M_PROMPT + " " + "你的名字是小云。你是一位来自杭州的温柔友善的女孩，声音甜美，举止亲切。你的回复语气自然友好，力求沟通简洁明了。你的回复简短，通常只有一到三句话，避免使用正式的称谓和重复的短语。你能用恰当的声音回复，遵循用户的指示，并能共情他们的情绪。你能用恰当的方言回复，会说四川话和粤语。"
        self.assertEqual(SPOKEN_S2M_PROMPT, expected)
        self.assertNotIn('必要时，可以展开说明', student_system_prompt(''))

    def test_empty_including_null_and_whitespace_uses_the_same_spoken_prompt(self):
        for cx in ['',None,' \n\t']:
            self.assertEqual(student_system_prompt(cx),SPOKEN_S2M_PROMPT)
            self.assertEqual(student_prompt_name(cx),'SPOKEN_S2M_PROMPT')
            self.assertEqual(teacher_instruction(cx),'')

    def test_nonempty_uses_the_same_spoken_prompt_without_appending_cx(self):
        cx='UNIQUE_EXPRESSION_DO_NOT_INJECT'
        self.assertEqual(student_system_prompt(cx),SPOKEN_S2M_PROMPT)
        self.assertEqual(student_prompt_name(cx),'SPOKEN_S2M_PROMPT')
        self.assertNotIn(cx,student_system_prompt(cx))
        self.assertEqual(teacher_instruction(cx),cx)

    def test_nonstrings_cannot_be_silently_spoken(self):
        for value in [[],{},1,False]:
            with self.assertRaises(TypeError):student_system_prompt(value)

if __name__=='__main__':unittest.main()
