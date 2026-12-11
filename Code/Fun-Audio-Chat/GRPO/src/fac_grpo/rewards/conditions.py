"""Expression text goes only to the teacher; all students use one spoken prompt."""

STUDENT_PROMPT_POLICY = "unified_official_spoken_v1"


def teacher_instruction(value):
    """An empty condition omits the instruction, without a default-style fallback."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError("c_x must be a string or null")
    return value.strip()


def student_prompt_name(condition):
    teacher_instruction(condition)  # Preserve c_x validation without selecting a prompt.
    return "SPOKEN_S2M_PROMPT"


def student_system_prompt(condition):
    from utils.constant import SPOKEN_S2M_PROMPT
    teacher_instruction(condition)
    return SPOKEN_S2M_PROMPT
