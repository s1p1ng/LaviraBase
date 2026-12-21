"""Refresh local verification evidence without importing models or running Habitat."""

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run(arguments):
    return subprocess.run([sys.executable, '-I', '-B'] + arguments, cwd=str(ROOT),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding='utf-8', errors='replace', shell=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='validation')
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted(path for path in ROOT.rglob('*.py')
                     if not any(part in {'.git', '__pycache__', 'data'} for part in path.relative_to(ROOT).parts))
    errors = []
    for path in sources:
        try:
            text = path.read_text(encoding='utf-8-sig')
            ast.parse(text, filename=str(path))
            if sys.version_info >= (3, 8):
                ast.parse(text, filename=str(path), feature_version=(3, 9))
        except (SyntaxError, ValueError) as error:
            errors.append({'file': path.relative_to(ROOT).as_posix(), 'error': str(error)})
    tests = run(['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'])
    (output / 'unittest.log').write_text(tests.stdout, encoding='utf-8')
    commands = run(['tools/planner_experiments.py', '--tag', 'offline_validation_20261221'])
    (output / 'dry_run_commands.txt').write_text(commands.stdout, encoding='utf-8')
    preflight = run(['tools/planner_experiments.py', '--tag', 'offline_validation_20261221', '--preflight',
        '--required-path', 'data/grounded_sam/GroundingDINO_SwinT_OGC.py',
        '--required-path', 'data/grounded_sam/groundingdino_swint_ogc.pth',
        '--required-path', 'data/grounded_sam/repvit_sam.pt'])
    (output / 'preflight.json').write_text(preflight.stdout, encoding='utf-8')
    try:
        readiness = json.loads(preflight.stdout)
    except ValueError:
        readiness = {}
    count = re.search(r'Ran (\d+) tests?', tests.stdout)
    passed = not errors and tests.returncode == 0 and commands.returncode == 0 and preflight.returncode in (0, 1)
    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'python_version': sys.version.split()[0],
        'syntax_files_checked': len(sources), 'syntax_errors': errors,
        'tests_run': int(count.group(1)) if count else None, 'test_exit_code': tests.returncode,
        'dry_run_exit_code': commands.returncode, 'preflight_exit_code': preflight.returncode,
        'offline_verification_passed': passed,
        'real_evaluation_ready': readiness.get('existence_checks_passed', False),
        'real_habitat_evaluation_performed': False, 'real_model_requests_performed': False,
        'limitations': 'Unit and stubbed integration checks only. Dependency discoverability does not verify compatibility or CUDA. No navigation performance claims.',
    }
    (output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
