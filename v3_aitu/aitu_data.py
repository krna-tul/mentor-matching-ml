"""AITU mentorship data: loading, vocabulary harmonisation, hard filters and UniSkill-schema pair texts.

Never reads `ground_truth_pairs` (only step3_evaluate.py does).
"""
from pathlib import Path
import json, os, sys
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
MODELS = HERE / 'models'; MODELS.mkdir(exist_ok=True)
# the dataset stays outside the repository; override with AITU_DATA=/path/to/file.json
DATA_PATH = Path(os.environ.get('AITU_DATA', ROOT.parent / 'mentorship_dataset_en.json'))

TOPIC_MAP = {
    'Active and interactive learning methods': 'Active learning methods',
    'Digital tools and AI in teaching': 'Digital tools and AI',
    'Lesson planning and structure': 'Lesson planning',
    'Syllabus development and updating': 'Syllabus development / updating',
    'Working with LMS, DU, Learn': 'Working with LMS (Learn, DU, etc.)',
}
FORMAT_MAP = {
    'Individual meeting (in person)': {'Individual consultation (in person)'},
    'Individual meeting (online)': {'Individual consultation (online)'},
    'Review of my materials': {'Review of teaching materials (syllabus, assignments)'},
    "I attend the mentor's class": {'Peer class observation'},
    'Correspondence / consultation via messenger': {'Individual consultation (online)'},  # assumption, see protocol §4
}

def canon(topics):
    return [TOPIC_MAP.get(t, t) for t in (topics or [])]

def load():
    d = json.loads(DATA_PATH.read_text(encoding='utf-8'))
    unknown = {f for e in d['mentees'] for f in e['preferred_formats']} - set(FORMAT_MAP)
    assert not unknown, f'unmapped mentee formats: {unknown}'
    return d['mentors'], d['mentees']

def schools(m):
    return {s.strip() for s in m['school'].split(';')}

def passes(mentee, mentor, use_format=True):
    """Hard filters of protocol §5 (capacity >= 1 here; joint capacities are enforced in the assignment)."""
    if mentee['school'] not in schools(mentor): return False
    if (mentor.get('max_mentees') or 0) < 1: return False
    if use_format:
        wanted = set().union(*(FORMAT_MAP[f] for f in mentee['preferred_formats']))
        if not wanted & set(mentor['interaction_formats']): return False
    return True

def pair_table():
    """All mentee x mentor pairs from the same school, with UniSkill-schema texts and filter flags."""
    mentors, mentees = load(); rows = []
    for e in mentees:
        for m in mentors:
            if e['school'] not in schools(m): continue
            title = '; '.join(canon(m['expertise_topics']) + ([m['other_expertise']] if m.get('other_expertise') else []))
            rows.append(dict(
                mentee_id=e['mentee_id'], mentor_id=m['mentor_id'], max_mentees=m['max_mentees'],
                skill_label='; '.join(canon(e['requested_topics'])), skill_description=e['help_request_text'] or '',
                course_title=title, matched_course_sentence=m['mentorship_approach_text'] or '',
                mentee_topics=set(canon(e['requested_topics'])), mentor_topics=set(canon(m['expertise_topics'])),
                pass_all=passes(e, m, True), pass_school=passes(e, m, False)))
    P = pd.DataFrame(rows)
    for c in ['skill_label', 'skill_description', 'course_title', 'matched_course_sentence']:
        P[c] = P[c].fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    P['skill_text'] = P.skill_label + ' ' + P.skill_description
    return P
