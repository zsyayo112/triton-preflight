"""从扫描记录里挑出启动失败的启动（自动调参自己会跳过的除外），每种芯片一份"""
import sys, os, json
sys.path.insert(0, '$REPO/results/compat'); import compat as C
for g in sys.argv[1:]:
    new, *_ = C.scan(g); bad = [r for r in new.values() if C.bad(r)]
    with open(f'$OUT/fail-{g}.jsonl', 'w', encoding='utf-8') as f: f.writelines(json.dumps({k: v for k, v in r.items() if k != 'skip'}, ensure_ascii=False) + '\n' for r in bad)
    print(g, len(new), '次启动，失败', len(bad))
