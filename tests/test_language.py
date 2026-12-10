"""The shared language check (src/publish/language.py). Run from the repo root: python -m pytest tests/"""

import pytest

from src.publish.language import probability_language

BAD = [
    "Brock Purdy will win the MVP.",
    "Jahmyr Gibbs is the favorite right now.",
    "Our pick is Joe Burrow.",
    "Our model predicts Purdy.",
    "The prediction board has Allen third.",
    "He's the projected winner.",
    "Purdy is a lock.",
    "His chances keep rising.",
    "Burrow is likely to finish first.",
    "The odds say Allen.",
    "A 40% shot at the award.",
    "The 49ers' win percentage is .917.",
    "Bet on Gibbs.",
]
GOOD = [
    "Brock Purdy's numbers look like a past MVP front-runner's.",
    "Jahmyr Gibbs is in the conversation.",
    "A dark horse with the strongest statistical case outside the top five.",
    "A 68% completion rate and a 5.4 TD to INT ratio.",
    "Model: nflverse stats projected to a 17-game pace, compared with past MVP vote-getters. Not a prediction.",
    "He blocked out the noise; the Packers' locker room is happy.",
    "Front Runners this week: Purdy, Gibbs, Burrow, Allen and Mahomes.",
]


@pytest.mark.parametrize("text", BAD)
def test_forbidden_language_is_caught(text):
    assert probability_language(text), text


@pytest.mark.parametrize("text", GOOD)
def test_allowed_language_passes(text):
    assert probability_language(text) == [], text


def test_reports_the_hits():
    assert [h.lower() for h in probability_language("He will win; he's our pick and the favorite.")] == \
        ["will win", "our pick", "favorite"]
