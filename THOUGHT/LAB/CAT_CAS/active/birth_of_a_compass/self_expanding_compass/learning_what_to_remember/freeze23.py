"""Check the digest recorded in the user thread before opening the transfer trial.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from hashlib import sha256
from pathlib import Path
import subprocess

NAMES = 'FutureQuestions.lean construct_questions.py extend_writer.py future_questions.py inquiry_cold.py inquiry_history.py learn_inquiry_again.py policy_trial.py score_inquiry_again.py run_inquiry_again.py reader23.holo discover23.holo first23.holo rule23.holo question_meaning.py meaning23.holo'.split()
PIN = 'b5612d13c4fbb81c4696ecbe76ac8ab2dd8df83fa7ac604e2337bba8d2eb6829'
REV = '5bd163858'


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    prefix = subprocess.check_output(['git','rev-parse','--show-prefix'],cwd=root).decode().strip()
    h = sha256()
    for name in NAMES:
        payload = (root/name).read_bytes()
        frozen = subprocess.check_output(['git','show',REV+':'+prefix+name],cwd=root)
        if frozen!=payload:
            raise ValueError('Local change to '+name)
        h.update((sha256(payload).hexdigest()+'  '+name+'\n').encode('ascii'))
    if h.hexdigest()!=PIN:
        raise ValueError('Different pre-score hash')
    print('pre-score freeze',len(NAMES),PIN)
