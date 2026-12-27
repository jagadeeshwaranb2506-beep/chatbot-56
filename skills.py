"""Built-in deterministic skills for math, date/time, utilities, and session memory."""

from __future__ import annotations

import ast
import math
import operator
import random
import re
import secrets
import string
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
    "min": min,
    "max": max,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_MATH_PREFIX_RE = re.compile(
    r"^(?:calculate|compute|evaluate|solve|what\s+is|what's)\s+(.+?)[\?\.]*$",
    re.IGNORECASE,
)
_EXPLICIT_MATH_CHARS_RE = re.compile(r"^[0-9a-zA-Z_\s\+\-\*/%\(\)\.,\^]+$")
_HAS_MATH_OP_RE = re.compile(r"[\+\-\*/%\^]|sqrt|sin|cos|tan|log|abs|round|ceil|floor|pow")

_SET_NAME_RE = re.compile(
    r"^(?:my\s+name\s+is|call\s+me)\s+([A-Za-z][A-Za-z\s'-]{0,30})[\.\!]*$",
    re.IGNORECASE,
)
_GET_NAME_RE = re.compile(
    r"^(?:what\s+is\s+my\s+name|what's\s+my\s+name|who\s+am\s+i|do\s+you\s+remember\s+my\s+name)\??$",
    re.IGNORECASE,
)

_DICE_RE = re.compile(r"\broll\s+(?:(\d+)\s*)?d(\d+)\b", re.IGNORECASE)
_WORD_COUNT_RE = re.compile(r"^(?:count\s+words|word\s+count)\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)


@dataclass
class SkillResult:
    """Result returned by a matching built-in skill."""

    reply: str
    skill_name: str
    confidence: float = 1.0
    suggestions: list[str] = field(default_factory=list)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large (max 1000)")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_FUNCS.get(node.func.id)
        if func is None or node.keywords:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(func(*args))
    raise ValueError("Unsupported expression")


def safe_eval_math(expression: str) -> float:
    """Safely evaluate a mathematical expression via AST whitelisting."""
    normalized = expression.replace("^", "**").strip()
    if len(normalized) > 200:
        raise ValueError("Expression is too long")
    tree = ast.parse(normalized, mode="eval")
    result = _eval_ast_node(tree)
    if math.isnan(result) or math.isinf(result):
        raise ValueError("Result is not finite")
    return result


def _format_number(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.8f}".rstrip("0").rstrip(".")


def _try_memory_skill(message: str, session: Any) -> SkillResult | None:
    stripped = message.strip()
    set_match = _SET_NAME_RE.match(stripped)
    if set_match:
        name = " ".join(set_match.group(1).split()).title()
        session.user_name = name
        return SkillResult(
            reply=f"Nice to meet you, **{name}**! I'll remember your name for this session.",
            skill_name="memory",
            suggestions=["What is my name?", "What can you do?"],
        )

    if _GET_NAME_RE.match(stripped):
        if session.user_name:
            return SkillResult(
                reply=f"Your name is **{session.user_name}**.",
                skill_name="memory",
                suggestions=["What can you do?", "/history"],
            )
        return SkillResult(
            reply="I don't know your name yet — tell me by saying `My name is <your name>`!",
            skill_name="memory",
            suggestions=["My name is Alex"],
        )
    return None


def _try_math_skill(message: str) -> SkillResult | None:
    stripped = message.strip()
    prefix_match = _MATH_PREFIX_RE.match(stripped)
    candidate = prefix_match.group(1).strip() if prefix_match else stripped

    if not _EXPLICIT_MATH_CHARS_RE.match(candidate) or not _HAS_MATH_OP_RE.search(candidate):
        return None
    # Require at least one digit or mathematical constant so plain words like "round" don't trigger math
    if not re.search(r"\d|\b(?:pi|e|tau)\b", candidate):
        return None

    try:
        value = safe_eval_math(candidate)
    except ZeroDivisionError:
        return SkillResult(
            reply="Math error: division by zero is undefined.",
            skill_name="calculator",
            suggestions=["Calculate (25 * 4) + sqrt(144)"],
        )
    except (ValueError, SyntaxError, TypeError, OverflowError):
        return None

    formatted = _format_number(value)
    return SkillResult(
        reply=f"`{candidate}` = **{formatted}**",
        skill_name="calculator",
        suggestions=["Calculate sqrt(2) * 10", "Roll 2d6"],
    )


def _try_datetime_skill(message: str) -> SkillResult | None:
    lower = message.strip().lower()
    if not any(
        phrase in lower
        for phrase in (
            "what time",
            "current time",
            "time is it",
            "today's date",
            "todays date",
            "what date",
            "current date",
            "what day is",
            "day of the week",
        )
    ):
        return None

    now = datetime.now()
    return SkillResult(
        reply=(
            f"Current local date & time: **{now.strftime('%A, %B %d, %Y')}** at "
            f"**{now.strftime('%I:%M:%S %p')}**."
        ),
        skill_name="datetime",
        suggestions=["Flip a coin", "What can you do?"],
    )


def _try_random_skill(message: str) -> SkillResult | None:
    lower = message.strip().lower()

    if any(p in lower for p in ("flip a coin", "coin flip", "toss a coin")):
        outcome = secrets.choice(["Heads", "Tails"])
        return SkillResult(
            reply=f"Coin flip result: **{outcome}**!",
            skill_name="utility",
            suggestions=["Flip a coin", "Roll 2d6"],
        )

    dice_match = _DICE_RE.search(lower)
    if dice_match or "roll a die" in lower or "roll dice" in lower:
        count = int(dice_match.group(1) or 1) if dice_match else 1
        sides = int(dice_match.group(2)) if dice_match else 6
        if count < 1 or count > 20 or sides < 2 or sides > 1000:
            return SkillResult(
                reply="Please roll between 1 and 20 dice with 2 to 1000 sides (e.g., `roll 2d6`).",
                skill_name="utility",
            )
        rolls = [random.SystemRandom().randint(1, sides) for _ in range(count)]
        total = sum(rolls)
        rolls_str = ", ".join(str(r) for r in rolls)
        summary = f" (total: **{total}**)" if count > 1 else ""
        return SkillResult(
            reply=f"Rolled `{count}d{sides}`: [{rolls_str}]{summary}",
            skill_name="utility",
            suggestions=["Roll d20", "Flip a coin"],
        )

    if any(p in lower for p in ("generate a password", "generate password", "random password", "strong password")):
        alphabet = string.ascii_letters + string.digits + "!@#$%^&*-_"
        pwd = "".join(secrets.choice(alphabet) for _ in range(16))
        return SkillResult(
            reply=f"Generated 16-character password: `{pwd}`",
            skill_name="utility",
            suggestions=["Generate a UUID", "What can you do?"],
        )

    if any(p in lower for p in ("generate uuid", "generate a uuid", "new uuid", "random uuid")):
        return SkillResult(
            reply=f"Generated UUID v4: `{uuid.uuid4()}`",
            skill_name="utility",
            suggestions=["Generate a strong password", "Roll 2d6"],
        )

    return None


def _try_text_stats_skill(message: str) -> SkillResult | None:
    match = _WORD_COUNT_RE.match(message.strip())
    if not match:
        return None
    text = match.group(1).strip()
    words = len(text.split())
    chars = len(text)
    chars_no_spaces = len(re.sub(r"\s+", "", text))
    return SkillResult(
        reply=(
            f"Text statistics — **Words**: {words}, **Characters**: {chars} "
            f"({chars_no_spaces} excluding spaces)."
        ),
        skill_name="text_stats",
    )


def run_skills(message: str, session: Any) -> SkillResult | None:
    """Run deterministic skills in priority order and return the first match."""
    for handler in (
        lambda m: _try_memory_skill(m, session),
        _try_text_stats_skill,
        _try_math_skill,
        _try_datetime_skill,
        _try_random_skill,
    ):
        result = handler(message)
        if result is not None:
            return result
    return None
