"""Expression text goes only to the teacher; all students use one spoken prompt."""

STUDENT_PROMPT_POLICY = "step_audio_2_s2s_v1"


def teacher_instruction(value):
    """An empty condition omits the instruction, without a default-style fallback."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("c_x must be a string or null")
    return value.strip()


