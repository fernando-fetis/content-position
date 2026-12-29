'''The measured numbers of the document, from the summaries of the experiments. Each claim is a fragment of main.typ written with its values computed here; a claim whose fragment is not in main.typ is out of date and is printed with its current values: python docs/notes/notes_numbers.py (exits 1 if any).'''
from __future__ import annotations

import sys
from math import ceil, floor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.plots import model_label
from src.utils.results import experiment_config, read
from src.utils.stats import spearman

LISTS = ('index', 'category', 'last_category', 'fixed_point', 'successor')
LENGTHS = (1024, 4096, 16384)


def summary(name: str) -> dict:
    return read(ROOT / 'experiments' / name, 'summary')


def at_least(x: float, digits: int = 2) -> str:
    '''The largest number of these digits that is at most x.'''
    return f'{floor(x * 10 ** digits + 1e-9) / 10 ** digits:g}'


def at_most(x: float, digits: int = 2) -> str:
    '''The smallest number of these digits that is at least x.'''
    return f'{ceil(x * 10 ** digits - 1e-9) / 10 ** digits:g}'


def span(x: list[float] | np.ndarray, digits: int = 2, sep: str = ' y ') -> str:
    '''The range of x, both ends rounded to the nearest.'''
    x = np.asarray(x)
    return f'{x.min():.{digits}f}{sep}{x.max():.{digits}f}'


def share(x: float, digits: int = 0) -> str:
    return f'{100 * x:.{digits}f}%'


def gmean(x: np.ndarray) -> float:
    return float(np.exp(np.log(x).mean()))


def code(model: str) -> str:
    return f'`{model_label(model)}`'


def behavior(s: dict) -> list[str]:
    cases = [c for m in s['cases'].values() for c in m.values()]
    prior = [c for m in s['urrutia'].values() for c in m.values()]
    ends = min(v for m in s['ends'].values() for v in m.values())
    return [
        f'es de al menos {at_least(ends)} en los {len(s["ends"])} modelos y en todas las tareas',
        f'está entre {span([c["interaction"]["median"] for c in cases], 3)}, y a lo más un {at_most(100 * max(c["interaction"]["above"] for c in cases), 1)}% de los cabezales supera el valor 0.2',
        f'($rho_"S"$ de al menos {at_least(min(c["spearman"] for c in prior), 3)}, y a lo más un {at_most(100 * max(c["opposite_sides"] for c in prior), 1)}% de los cabezales quedan en lados opuestos',
        f'todos a distancia menor que {at_most(max(c["opposite_distance"] for c in prior), 3)} de dicho valor',
    ]


def toy_heads(s: dict, cfg: dict) -> list[str]:
    runs = {(task, kind): r for task, kinds in s['tasks'].items() for kind, r in kinds.items()}
    vertex, late = {'shift': 0, 'search': 1, 'fixed_point': 2}, np.asarray(cfg['train']['track']) >= 100
    others = max(r['without_vertex'].max() for k, r in runs.items() if k != ('search', 'arithmetic'))
    hard = runs['search', 'arithmetic']['without_vertex']
    solve = 'resuelven' if all((r['fraction'] == 1).all() for r in runs.values()) else 'no siempre resuelven'
    return [
        f'Los {sum(len(r["fraction"]) for r in runs.values())} cabezales {solve} su tarea en todos los contextos de prueba',
        f'con una coordenada del vértice mayor que {at_least(min(r["trajectory"][:, late, vertex[t]].min() for (t, _), r in runs.items()), 1)} desde el paso 100',
        f'resuelven a lo más un {at_most(100 * others, 0)}% de ellos',
        f'resuelven entre un {share(hard.min())} y un {share(hard.max())} de los contextos',
    ]


def consistency(s: dict) -> list[str]:
    by_model = s['consistency']
    C = list(by_model.values())
    common = {m: c['common'] for m, c in by_model.items()}
    low, high = min(common, key=common.get), max(common, key=common.get)
    group = lambda key, n: [c['groups'][str(n)][key] for c in C]
    formats = lambda key, ns: [c['formats'][str(n)][key] for c in C for n in ns]
    other = [c['sink_thresholds'][t] for c in C for t in ('0.6', '0.9')]
    sinks = {t: max(max(c['sink_thresholds'][t]['sink'].values()) for c in C) for t in ('0.6', '0.9')}
    grid = lambda key: min(g[key] for c in other for g in c['groups'].values())
    few = [m for m, c in by_model.items() if c['sink_thresholds']['0.6']['common'] < 0.1]
    level = [{n: c['ph_mean'][f'{t}_{n}'] for n in (12, *LENGTHS)} for c in C for t in ('index', 'category', 'last_category', 'successor', 'text')]
    text = [c['ph_mean']['text_12'] for c in C]
    lists = [c['ph_mean'][f'{t}_12'] for c in C for t in LISTS]
    most_sinks = all(min(c['non_sink'], key=c['non_sink'].get) == 'text_12' for c in C)
    grows = all(r[1024] < r[4096] < r[16384] for r in level) and all(r[12] < r[4096] for r in level)
    below = all(c['formats'][str(n)]['lists_text'] < c['formats'][str(n)]['lists'] for c in C for n in LENGTHS)
    return [
        f'entre un {share(min(v for c in C for v in c["non_sink"].values()))} y un {share(max(v for c in C for v in c["non_sink"].values()))} de los cabezales de un modelo no son sink',
        'la tarea con más cabezales sink es `text`$(12)$ en los 7 modelos' if most_sinks else 'la tarea con más cabezales sink varía',
        f'conserva entre un {share(common[low])} ({code(low)}) y un {share(common[high])} ({code(high)}) de ellos',
        f'$rho_"intra" (D) >= {at_least(min(c["split_half"].min() for c in C), 3)}$)',
        f'$overline(rho)_"inter" (cal(D)_12)$ oscila entre {span(group("spearman_mean", 12))} según el modelo',
        f'$eta^2 (cal(D)_12)$ oscila entre {span(group("eta2", 12))})',
        f'$sigma_"task" (cal(D)_12)$ oscila entre {span(group("sd_median", 12), 3)})',
        f'solo entre un {share(min(group("same_class", 12)))} y un {share(max(group("same_class", 12)))} de los cabezales tiene la misma clase',
        f'está entre {span(text)} en `text`$(12)$, y entre {span(lists)} en las demás',
        f'donde entre un {share(min(min(group("same_class", n)) for n in LENGTHS))} y un {share(max(max(group("same_class", n)) for n in LENGTHS))} de los cabezales conserva la suya',
        f'entre pares de tareas de lista es de al menos {at_least(min(formats("lists", LENGTHS)))} en los 7 modelos',
        f'`text`$(N)$ está entre {span(formats("lists_text", LENGTHS))}, y es menor que la anterior en todos los modelos y largos' if below else 'la correlación con text no siempre es menor',
        f'(al menos {at_least(min(formats("lists", [12])))} entre listas, y entre {span(formats("lists_text", [12]))} entre una lista y `text`$(12)$)',
        f'pasa de un {share(1 - min(v for c in C for v in c["non_sink"].values()))} a un {share(sinks["0.6"])} y a un {share(sinks["0.9"])}, respectivamente',
        f'con ambos umbrales, $rho_"intra" (D) >= {at_least(min(c["split_half"].min() for c in other))}$ y, en todo largo $N$, $overline(rho)_"inter" (cal(D)_N) >= {at_least(grid("spearman_mean"))}$ y $eta^2 (cal(D)_N) >= {at_least(grid("eta2"))}$',
        f'conserva menos de un 10% de los cabezales en {" y en ".join(map(code, few))}',
        'crece de $N = 1024$ a $N = 4096$ y de $N = 4096$ a $N = 16384$ en las 5 tareas medidas en todos los largos y en los 7 modelos' if grows else 'el nivel de P_h no siempre crece',
        f'no crece en {sum(r[1024] <= r[12] for r in level)} de las {len(level)} combinaciones de tarea y modelo',
    ]


def causal(s: dict) -> list[str]:
    models, edits = s['models'], s['comparisons']['edits']
    solving = lambda case: [m for m, r in models.items() if case in r['solved']]
    joined = lambda ms: ', '.join(map(code, ms[:-1])) + f' y {code(ms[-1])}'
    p, q, e = (edits[f'no_{k}'] for k in ('position', 'symbolic', 'interaction'))
    n = p['combinations']
    ordered = p['pos_over_sym'] == n == q['sym_over_pos']
    return [
        f'Los {len(solving("category_4096"))} modelos resuelven `category`$(4096)$, {len(solving("successor_4096"))} resuelven `successor`$(4096)$ ({joined(solving("successor_4096"))}) y {len(solving("last_category_12"))} resuelven `last category`$(12)$ ({joined(solving("last_category_12"))})',
        f'en las {n} combinaciones#footnote' if ordered else f'el orden se cumple en {p["pos_over_sym"]} y {q["sym_over_pos"]} de {n}',
        f'aumenta la entropía cruzada entre {span(p["text_range"]["positional"], 1)} nats por token según el modelo',
        f'la aumenta a lo más {max(p["text_range"][g][1] for g in ("symbolic", "interacting", "random")):.2f}',
        f'daña más a $G_"pos"^psi$ que a su control en {p["over_control"]["positional"]} de las {n} combinaciones',
        f'que a su control también en {q["over_control"]["symbolic"]} de las {n}',
        f'a lo más {e["all_longest"][1]:.1f} nats en las tareas de $cal(D)_4096$, frente a al menos {q["all_longest"][0]:.1f} nats',
        f'solo en {e["over_control"]["interacting"]} de las {n} combinaciones',
    ]


def budget(s: dict) -> list[str]:
    long = [c for m in s['cases'].values() for name, c in m.items() if name.endswith(('_4096', '_16384'))]
    above = np.concatenate([c['plane']['turns'][c['plane']['phi'] > 0.505] for c in long])
    excess = max(c['plane']['phi_excess'] for c in long)
    return [
        f'salvo errores numéricos menores que $10^({ceil(np.log10(excess))})$' if excess > 0 else 'todos los planos la cumplen',
        f'solo lo superan en más de 0.005 algunos planos de entre {span(above, 1)} vueltas',
    ]


def planes(s: dict) -> list[str]:
    M, compared = s['models'], s['comparison']['planes']
    settings = sum(compared['variance - norm']['0.25'].values())
    counts = lambda pair, f: ' / '.join(str(compared[pair][f][k]) for k in ('below', 'zero', 'above'))
    row = lambda label, f: f'[{label}], ' + ', '.join(f'[{counts(f"variance - {r}", f)}]' for r in ('norm', 'mkl', 'elitekv', 'variance_4096', 'variance_16000'))
    signed = lambda x: f'$-{-x:.2f}$' if x < 0 else f'{x:.2f}'
    rho = lambda r: [m['score_correlation'][r] for m in M.values()]
    ratio = lambda kind: [a[kind] for m in M.values() for a in m['allocation'].values()]
    speed = [m['seconds']['elitekv_over_parts'] for m in M.values()]
    kept = lambda key: [t[key] for m in M.values() for t in m['transport'].values()]
    calibrated = [m['predicted_cost'][k]['variance'] for m in M.values() for k in ('wiki_1024', 'code_1024')]
    quarter = [compared[f'{a} - elitekv']['0.25']['below'] for a in ('global', 'per_layer')] + [compared[f'variance - {a}']['0.25']['above'] for a in ('global', 'per_layer')]
    shrinks = s['norm_to_variance']
    loss = lambda rule, f: np.array([k[f][rule] for m in M.values() for k in m['loss_increase'].values()])
    rules = ('high', 'norm', 'mkl', 'elitekv', 'bound', 'variance', 'cost', 'variance_4096', 'variance_16000', 'global', 'per_layer')
    within = [spearman(*zip(*((v[r], m['loss_increase']['wiki_1024'][f][r]) for r in rules if r in v))) for m in M.values() for f, v in m['removed_variance'].items()]
    change = {name: {r: c['category_16384'] for r, c in m['logprob_change'].items()} for name, m in M.items()}
    return [
        row('1/16', '0.0625'), row('1/8', '0.125'), row('1/4', '0.25'),
        '[$rho_"S"$], ' + ', '.join(f'[{signed(min(rho(r)))} a {signed(max(rho(r)))}]' for r in ('norm', 'mkl', 'elitekv', 'variance_4096', 'variance_16000')),
        f'en cuántas de las {settings} ternas de modelo, corpus y longitud',
        f'de {min(speed):.0f} a {max(speed):.0f} veces más rápido que el orden de EliteKV',
        f'en los {shrinks["wiki"]["shrinks"]} modelos con WikiText-2 y en {shrinks["code"]["shrinks"]} de los {shrinks["code"]["models"]} con `code`',
        f'conserva de {100 * min(kept("common_transported")):.0f} a {share(max(kept("common_transported")))} de los planos que elige la calibración larga, frente a {100 * min(kept("common_calibration")):.0f} a {share(max(kept("common_calibration")))} del puntaje sin transportar',
        f'($rho_"S"$ de {span(calibrated, sep=" a ")}, @fig:cost-loss)',
        f'reduce el costo predicho de la regla a entre {span(ratio("global"))} veces su valor, y la asignación por capa, a entre {span(ratio("per_layer"))} veces',
        f'(de {min(quarter)} a {max(quarter)} de las {settings} ternas)',
        *(f'[{label}], ' + ', '.join(f'[{np.median(loss(r, f)):.2f}]' for r in ('norm', 'mkl', 'high', 'elitekv', 'variance', 'per_layer', 'global')) for label, f in (('1/16', '0.0625'), ('1/8', '0.125'), ('1/4', '0.25'))),
        f'también pierde más en media en las {min((loss("high", f) > loss("variance", f)).sum() for f in ("0.0625", "0.125", "0.25"))} ternas, con toda fracción',
        f'en {compared["variance - elitekv"]["0.25"]["below"]} de las {settings}, y las otras {compared["variance - elitekv"]["0.25"]["above"]} son las de los Qwen a 4096 tokens',
        f'(está entre {span([m["predicted_cost"][k]["variance"] for m in M.values() for k in ("wiki_4096", "code_4096")])} en los {len(M)} modelos)',
        f'$rho_"S"$ está entre {span(within)} en WikiText-2 a 1024 tokens',
        f'la asignación por capa pierde {gmean(loss("per_layer", "0.125") / loss("elitekv", "0.125")):.2f} veces lo que pierde EliteKV, y la global, {gmean(loss("global", "0.125") / loss("elitekv", "0.125")):.2f} veces',
        f'(en los otros {sum(change[m]["mkl"] > change[m]["variance"] for m in change)} pierde más que el criterio KL)',
    ]


def heads_layers(s: dict) -> list[str]:
    M = s['models']
    single = lambda key: [m['rotation']['single_layers'][key]['spearman_variance'] for m in M.values()]
    heads = [v for m in M.values() for v in m['rotation']['predicted_cost']['heads'].values()]
    layers, drawn = s['comparison']['layers'], [s['comparison']['layers'][f'variance - random_{i}'] for i in range(3)]
    loss = lambda rule: np.array([k[rule] for m in M.values() for k in m['rotation']['layers']['loss_increase'].values()])
    fails = [n for n, m in M.items() if max(m['rotation']['predicted_cost']['layers'].values()) < 0.5]
    return [
        f'con $rho_"S"$ sobre las capas de {span(single("wiki_1024"), sep=" a ")} en WikiText-2 y de {span(single("code_1024"), sep=" a ")} en `code`',
        f'como la pérdida en los {len(M)} modelos ($rho_"S"$ de {span(heads, sep=" a ")}), y los de capas solo en {len(M) - len(fails)}: en {" y ".join(map(code, fails))}',
        f'(en las {layers["variance - interleaved"]["below"]} ternas, donde este pierde {gmean(loss("interleaved") / loss("variance")):.1f} veces lo que ella en media geométrica)',
        f'las primeras capas (en las {layers["variance - first"]["below"]})',
        f'(en {sum(d["below"] for d in drawn)} de las {sum(sum(d.values()) for d in drawn)} comparaciones, y lo mismo en las otras {sum(d["zero"] for d in drawn)})',
        f'({layers["variance - last"]["above"]} de las {sum(layers["variance - last"].values())} ternas, todas en los 2 modelos más pequeños), lo mismo en {layers["variance - last"]["zero"]} y más en las otras {layers["variance - last"]["below"]}',
    ]


def finetune(s: dict) -> list[str]:
    tokens = [t / 1e6 for t in next(iter(s['models'].values()))['tokens']]
    final = {rule: g[-1] for rule, g in s['models']['qwen2.5-0.5b']['gap']['wiki_1024'].items()}
    return [
        f'tras 0, {tokens[1]:.2f}, {tokens[2]:.1f}, {tokens[3]:.1f} y {tokens[4]:.1f} millones de tokens',
        f'la brecha final es de {final["variance"]:.3f} nats con la regla de la varianza y de {final["high"]:.3f} con los planos más rápidos',
    ]


def main() -> None:
    measure, plane_rules = summary('01_measure'), summary('04_planes')
    claims = {
        'sec:ratios, sec:deviations': behavior(measure),
        'sec:pure-tasks': toy_heads(summary('02_toy_heads'), experiment_config('02_toy_heads')),
        'sec:consistency': consistency(measure),
        'sec:causal': causal(summary('03_causal')),
        'sec:context-length': budget(measure),
        'sec:plane-selection': planes(plane_rules),
        'sec:finetune': finetune(summary('05_finetune')),
        'sec:heads-layers': heads_layers(plane_rules),
    }
    text, stale = (ROOT / 'docs' / 'notes' / 'main.typ').read_text(), 0
    for section, fragments in claims.items():
        print(section)
        for fragment in fragments:
            ok = fragment in text
            stale += not ok
            print(f'  {"ok   " if ok else "STALE"} {fragment}')
    print(f'{stale} of {sum(map(len, claims.values()))} claims out of date')
    sys.exit(1 if stale else 0)


if __name__ == '__main__':
    main()
