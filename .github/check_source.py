"""Bounded tracked source check, not a comprehensive secret scanner."""
import ast
from pathlib import Path
import re
import subprocess
import sys

EXPECTED={'.github/check_source.py','.github/workflows/ci.yml','.gitignore','AGENTS.md','README.md','app.js','archive_reader.py','bert.py','index.html','run.sh','server.py','style.css','tests/test_archive_reader.py','tests/test_bert_cpu.py','tests/test_server.py','docs/ARCHITECTURE.md','docs/PIPELINE.md'}
RULES={
 'private key':r'-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----',
 'GitHub token':r'(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})',
 'AWS access key ID':r'(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])',
 'Google API key':r'AIza[A-Za-z0-9_-]{35}',
 'Slack token':r'xox[baprs]-[0-9A-Za-z-]{20,}',
 'OpenAI project key':r'(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-)[A-Za-z0-9_-]{30,}',
 'credential-bearing URL':r'https?://[^\s/@:]+:[^\s/@]+@',
}

def findings(text):return [label for label,pattern in RULES.items() if re.search(pattern,text)]

def main():
    assert findings('gh'+'p_'+'A'*36)==['GitHub token']
    assert findings('-----BEGIN '+'PRIVATE KEY-----')==['private key']
    assert findings('https'+ '://synthetic-user:synthetic-password@localhost')==['credential-bearing URL']
    tracked=set(subprocess.check_output(['git','ls-files','-z']).decode().rstrip('\0').split('\0'))
    if tracked!=EXPECTED:print('Unexpected or missing tracked source files.');return 1
    problems=[]
    for name in sorted(tracked):
        path=Path(name)
        if path.is_symlink() or not path.is_file() or path.stat().st_size>256*1024:problems.append(f'{name}: unsuitable source file');continue
        try:text=path.read_text(encoding='utf8')
        except UnicodeError:problems.append(f'{name}: not UTF-8');continue
        problems.extend(f'{name}: possible {label} (value withheld)' for label in findings(text))
        if path.suffix=='.py':
            try:ast.parse(text,filename=name)
            except SyntaxError:problems.append(f'{name}: invalid Python syntax')
    if problems:print('\n'.join(problems),file=sys.stderr);return 1
    print(f'Checked {len(tracked)} tracked source files; known credential patterns absent.')
    return 0

if __name__=='__main__':raise SystemExit(main())
