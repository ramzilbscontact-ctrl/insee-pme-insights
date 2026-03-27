"""
INSEE Data Builder — PME-Focused Analysis Pipeline
Fetches INSEE datasets, applies PME filtering, computes sector health scores,
and outputs clean JSON for the static dashboard.

Run: python3 build_data.py
"""
import json, os, sys
import pandas as pd
import numpy as np
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# Human-readable sector labels (INSEE TITLE_FR → clean name)
# ─────────────────────────────────────────────────────────────
SECTOR_LABELS = {
    # Créations / Défaillances
    'industrie manufacturière': 'Industrie manufacturière',
    'industries extractives': 'Industries extractives',
    'construction': 'Construction & BTP',
    'commerce': 'Commerce',
    'transport': 'Transport & Logistique',
    'hébergement et restauration': 'Hôtellerie-Restauration',
    'hébergement': 'Hôtellerie-Restauration',
    'information et communication': 'Numérique & IT',
    'activités financières': 'Finance & Assurance',
    'activités immobilières': 'Immobilier',
    'soutien aux entreprises': 'Services aux entreprises',
    'enseignement': 'Enseignement & Formation',
    'santé': 'Santé & Action sociale',
    'activités scientifiques': 'Conseil & Ingénierie',
    # CA Services
    'entreposage et stockage': 'Entreposage & Logistique',
    'programmation informatique': 'Développement logiciel',
    'gestion d\'installations informatiques': 'Infogérance IT',
    'télécommunication': 'Télécommunications',
    'aménagement paysager': 'Paysagisme',
    'hébergement touristique': 'Hébergement touristique',
    'transports aériens': 'Transport aérien',
    'activités juridiques': 'Services juridiques',
    'activités comptables': 'Expertise comptable',
    'publicité': 'Publicité & Communication',
    'nettoyage': 'Nettoyage & Propreté',
    'sécurité': 'Sécurité privée',
    # CA Commerce
    'commerce de détail': 'Commerce de détail',
    'intermédiaires du commerce': 'Commerce intermédiaire',
    'commerce de gros': 'Commerce de gros',
    'éventaires et marchés': 'Commerce ambulant',
    # Production
    'agroalimentaire': 'Agroalimentaire',
    'pharmaceutique': 'Industrie pharmaceutique',
    'automobile': 'Automobile',
    'caoutchouc': 'Caoutchouc & Plastiques',
    # Conjoncture
    'industrie automobile': 'Automobile',
    'fabrication d\'autres matériel': 'Équipements industriels',
    'industrie manufacturière, in': 'Industrie (ensemble)',
}

# Keywords to EXCLUDE large-enterprise-only series
EXCLUDE_LARGE = [
    '250 salariés ou plus', 'grandes entreprises', '5000 salariés',
    '1000 salariés', 'ETI', 'grande entreprise',
]

# ─────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────
def safe_json(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return round(float(obj), 2)
    if isinstance(obj, (np.ndarray,)): return obj.tolist()
    if isinstance(obj, pd.Timestamp): return str(obj)
    if pd.isna(obj): return None
    return obj

def load_ds(ds_id):
    from pynsee.macrodata import get_dataset
    print(f"  Fetching {ds_id}...", end=" ", flush=True)
    df = get_dataset(ds_id)
    print(f"OK ({len(df)} rows)")
    return df

def filter_years(df, years=7):
    if 'TIME_PERIOD' in df.columns:
        cutoff = str(pd.Timestamp.now().year - years)
        return df[df['TIME_PERIOD'] >= cutoff].copy()
    return df

def exclude_large_enterprises(df):
    """Filter out series that specifically concern large enterprises."""
    if 'TITLE_FR' not in df.columns:
        return df
    mask = ~df['TITLE_FR'].str.lower().str.contains(
        '|'.join(EXCLUDE_LARGE), case=False, na=False
    )
    return df[mask].copy()

def clean_label(raw_title):
    """Convert raw INSEE title to human-readable label."""
    t = str(raw_title).lower()
    for key, label in SECTOR_LABELS.items():
        if key in t:
            return label
    # Fallback: clean up the raw title
    clean = str(raw_title)
    for prefix in ['Nombre de créations d\'entreprises - ',
                   'Nombre de défaillances d\'entreprises par date de jugement - ',
                   'Indice de chiffre d\'affaires - ',
                   'Indice brut de la production industrielle (base 100 en 2021) - ',
                   'Enquête mensuelle de conjoncture dans l\'Industrie - ',
                   'Enquête trimestrielle de conjoncture dans les services - ',
                   'Enquête mensuelle dans le commerce de détail et l\'automobile - ',
                   'Enquête mensuelle de conjoncture dans l\'industrie du bâtiment - ']:
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    # Remove trailing technical info
    for suffix in [' - Ensemble - France', ' - Données mensuelles', ' - Données brutes',
                   ' (NAF rév. 2', ' (base 100', ' - Cumul brut', ' - Nivea',
                   ' - France -', ' - Tous secteurs']:
        idx = clean.find(suffix)
        if idx > 0:
            clean = clean[:idx]
    return clean.strip()[:60]

def series_to_traces(df, max_series=12, clean_names=True):
    traces = []
    if 'TITLE_FR' not in df.columns or 'OBS_VALUE' not in df.columns:
        return traces
    for title in df['TITLE_FR'].unique()[:max_series]:
        sub = df[df['TITLE_FR'] == title].sort_values('TIME_PERIOD')
        vals = sub['OBS_VALUE'].dropna()
        if len(vals) < 3:
            continue
        name = clean_label(title) if clean_names else str(title)[:80]
        traces.append({
            'name': name,
            'x': sub['TIME_PERIOD'].astype(str).tolist(),
            'y': [safe_json(v) for v in sub['OBS_VALUE'].tolist()],
        })
    return traces

def compute_trend(vals):
    """Compute trend statistics for a numeric series."""
    vals = vals.dropna()
    if len(vals) < 4:
        return None
    recent = vals.tail(6)
    slope = float(np.polyfit(range(len(recent)), recent.values, 1)[0]) if len(recent) >= 3 else 0
    vol = float(vals.tail(12).std())
    mean_v = abs(float(vals.tail(12).mean()))
    cv = (vol / mean_v * 100) if mean_v > 0 else 0
    current = float(vals.iloc[-1])
    hist_mean = float(vals.mean())
    pct_vs_mean = ((current - hist_mean) / abs(hist_mean) * 100) if hist_mean != 0 else 0
    growth = float((recent.iloc[-1] - recent.iloc[0]) / abs(recent.iloc[0]) * 100) if len(recent) > 1 and recent.iloc[0] != 0 else 0

    return {
        'current': round(current, 1),
        'mean': round(hist_mean, 1),
        'slope': round(slope, 3),
        'cv': round(cv, 1),
        'pct_vs_mean': round(pct_vs_mean, 1),
        'growth': round(growth, 1),
    }

# ─────────────────────────────────────────────────────────────
# Build functions
# ─────────────────────────────────────────────────────────────

def build_climat(years=7):
    df = filter_years(load_ds('CLIMAT-AFFAIRES'), years)
    traces = series_to_traces(df)
    metrics = []
    for title in df['TITLE_FR'].unique():
        sub = df[df['TITLE_FR'] == title].sort_values('TIME_PERIOD')
        if len(sub) > 0:
            val = safe_json(sub['OBS_VALUE'].iloc[-1])
            prev = safe_json(sub['OBS_VALUE'].iloc[-2]) if len(sub) > 1 else val
            metrics.append({
                'name': clean_label(title),
                'value': val,
                'prev': prev,
                'delta': round(val - prev, 1) if isinstance(val, (int, float)) and isinstance(prev, (int, float)) else 0,
                'date': str(sub['TIME_PERIOD'].iloc[-1]),
            })
    return {'traces': traces, 'metrics': metrics}

def build_pib(years=7):
    df = filter_years(load_ds('CNA-2020-PIB'), years)
    return {'traces': series_to_traces(df)}

def build_production(years=7):
    df = filter_years(load_ds('IPI-2021'), years)
    df = exclude_large_enterprises(df)
    if 'TITLE_FR' in df.columns:
        kw = ['ensemble', 'industrie manufacturière', 'agroalimentaire',
              'pharmaceutique', 'automobile', 'caoutchouc', 'bois', 'textile']
        titles = df['TITLE_FR'].unique()
        sel = [t for t in titles if any(k in str(t).lower() for k in kw)][:8]
        if sel: df = df[df['TITLE_FR'].isin(sel)]
    return {'traces': series_to_traces(df, 8)}

def build_entreprises(years=7):
    # Créations
    crea = filter_years(load_ds('CREATIONS-ENTREPRISES'), years)
    crea = exclude_large_enterprises(crea)
    if 'TITLE_FR' in crea.columns:
        kw = ['industrie manufacturière - ensemble', 'construction - ensemble',
              'commerce - ensemble', 'transport - ensemble',
              'hébergement et restauration - ensemble',
              'information et communication - ensemble',
              'activités financières - ensemble',
              'activités immobilières - ensemble',
              'soutien aux entreprises', 'enseignement']
        titles = crea['TITLE_FR'].unique()
        sel = [t for t in titles if any(k in str(t).lower() for k in kw)][:10]
        if sel: crea = crea[crea['TITLE_FR'].isin(sel)]

    # Défaillances
    defail = filter_years(load_ds('DEFAILLANCES-ENTREPRISES'), years)
    defail = exclude_large_enterprises(defail)
    if 'TITLE_FR' in defail.columns:
        kw = ['industrie', 'construction', 'commerce', 'hébergement',
              'information', 'transport', 'immobil', 'ensemble']
        titles = defail['TITLE_FR'].unique()
        sel = [t for t in titles if any(k in str(t).lower() for k in kw)][:8]
        if sel: defail = defail[defail['TITLE_FR'].isin(sel)]

    # Compute per-sector analysis
    sector_analysis = []
    if 'TITLE_FR' in crea.columns:
        for title in crea['TITLE_FR'].unique():
            vals = crea[crea['TITLE_FR'] == title].sort_values('TIME_PERIOD')['OBS_VALUE']
            if len(vals) >= 6:
                trend = compute_trend(vals)
                if trend:
                    sector_analysis.append({
                        'sector': clean_label(title),
                        'raw_title': str(title),
                        'type': 'creations',
                        **trend,
                    })

    defail_analysis = []
    if 'TITLE_FR' in defail.columns:
        for title in defail['TITLE_FR'].unique():
            vals = defail[defail['TITLE_FR'] == title].sort_values('TIME_PERIOD')['OBS_VALUE']
            if len(vals) >= 6:
                trend = compute_trend(vals)
                if trend:
                    defail_analysis.append({
                        'sector': clean_label(title),
                        'raw_title': str(title),
                        'type': 'defaillances',
                        **trend,
                    })

    return {
        'creations': series_to_traces(crea, 10),
        'defaillances': series_to_traces(defail, 8),
        'sector_creations': sector_analysis,
        'sector_defaillances': defail_analysis,
    }

def build_sectors(years=7):
    sectors = {}
    configs = {
        'industrie': ('ENQ-CONJ-ACT-IND', ['perspective générale', 'production passée',
                       'carnet de commandes global', 'stocks de produits finis']),
        'services': ('ENQ-CONJ-SERV', ['activité passée', 'demande prévue',
                      'activité prévue', 'chiffre d\'affaires passé']),
        'commerce': ('ENQ-CONJ-COM-DET', ['perspectives d\'activité', 'ventes passées',
                      'intentions de commandes', 'stocks']),
        'batiment': ('ENQ-CONJ-IND-BAT', ['activité passée', 'activité prévue',
                      'carnets de commandes', 'effectifs']),
    }
    for name, (ds_id, keywords) in configs.items():
        df = filter_years(load_ds(ds_id), years)
        df = exclude_large_enterprises(df)
        if 'TITLE_FR' in df.columns:
            titles = df['TITLE_FR'].unique()
            sel = [t for t in titles if any(k in str(t).lower() for k in keywords)][:5]
            if not sel: sel = list(titles[:4])
            df = df[df['TITLE_FR'].isin(sel)]
        traces = series_to_traces(df, 5)

        # Compute latest values for summary
        latest_values = {}
        for t in traces:
            valid = [v for v in t['y'] if v is not None]
            if valid:
                latest_values[t['name']] = valid[-1]

        sectors[name] = {
            'traces': traces,
            'latest': latest_values,
        }
    return sectors

def build_pme_analysis(years=7):
    """
    Core PME analysis: cross-references creations, defaillances, CA trends,
    and confidence surveys to produce a per-sector health score.

    Scoring methodology (0-100):
    - Dynamisme créations (25%): growth trend of new business creation
    - Risque défaillances (25%): INVERTED — rising failures = penalty
    - Ratio santé (20%): creations / defaillances ratio
    - Tendance CA (15%): revenue trend from CA indices
    - Confiance (15%): survey confidence indicators
    """
    print("  Computing PME sector health scores...")

    # ── 1. Load créations ──
    crea = filter_years(load_ds('CREATIONS-ENTREPRISES'), years)
    crea = exclude_large_enterprises(crea)

    # ── 2. Load défaillances ──
    defail = filter_years(load_ds('DEFAILLANCES-ENTREPRISES'), years)
    defail = exclude_large_enterprises(defail)

    # ── 3. Load CA indices ──
    ca_serv = filter_years(load_ds('ICA-2021-SERVICES'), years)
    ca_comm = filter_years(load_ds('ICA-2021-COMMERCE'), years)

    # ── 4. Load confidence ──
    climat = filter_years(load_ds('CLIMAT-AFFAIRES'), years)

    # ── Map sectors ──
    SECTOR_MAP = {
        'Industrie manufacturière': {
            'crea_kw': ['industrie manufacturière - ensemble'],
            'defail_kw': ['industrie'],
            'ca_kw': [],
            'icon': '🏭',
            'desc': 'Fabrication, transformation, production industrielle',
        },
        'Construction & BTP': {
            'crea_kw': ['construction - ensemble'],
            'defail_kw': ['construction'],
            'ca_kw': [],
            'icon': '🏗️',
            'desc': 'Bâtiment, travaux publics, génie civil',
        },
        'Commerce': {
            'crea_kw': ['commerce - ensemble'],
            'defail_kw': ['commerce'],
            'ca_kw': ['commerce de détail', 'commerce de gros'],
            'icon': '🛒',
            'desc': 'Vente au détail, gros, distribution',
        },
        'Transport & Logistique': {
            'crea_kw': ['transport - ensemble'],
            'defail_kw': ['transport'],
            'ca_kw': ['entreposage', 'transport'],
            'icon': '🚚',
            'desc': 'Fret, livraison, entreposage, logistique',
        },
        'Hôtellerie-Restauration': {
            'crea_kw': ['hébergement et restauration - ensemble'],
            'defail_kw': ['hébergement'],
            'ca_kw': ['hébergement'],
            'icon': '🍽️',
            'desc': 'Restaurants, hôtels, tourisme, cafés',
        },
        'Numérique & IT': {
            'crea_kw': ['information et communication - ensemble'],
            'defail_kw': ['information'],
            'ca_kw': ['programmation', 'informatique', 'télécommunication'],
            'icon': '💻',
            'desc': 'Développement logiciel, IT, télécoms, digital',
        },
        'Finance & Assurance': {
            'crea_kw': ['activités financières - ensemble'],
            'defail_kw': ['financ'],
            'ca_kw': [],
            'icon': '🏦',
            'desc': 'Banque, assurance, gestion de patrimoine',
        },
        'Immobilier': {
            'crea_kw': ['activités immobilières - ensemble'],
            'defail_kw': ['immobil'],
            'ca_kw': ['immobil'],
            'icon': '🏠',
            'desc': 'Agences, gestion locative, promotion',
        },
        'Services aux entreprises': {
            'crea_kw': ['soutien aux entreprises'],
            'defail_kw': ['service'],
            'ca_kw': ['nettoyage', 'sécurité', 'comptab', 'juridiq'],
            'icon': '💼',
            'desc': 'Conseil, comptabilité, nettoyage, intérim',
        },
    }

    def find_growth(df, keywords):
        """Find matching series and compute growth."""
        if 'TITLE_FR' not in df.columns:
            return None
        for kw in keywords:
            matches = df[df['TITLE_FR'].str.lower().str.contains(kw, case=False, na=False)]
            if len(matches) > 0:
                for title in matches['TITLE_FR'].unique():
                    vals = matches[matches['TITLE_FR'] == title].sort_values('TIME_PERIOD')['OBS_VALUE']
                    trend = compute_trend(vals)
                    if trend:
                        return trend
        return None

    results = []
    for sector_name, cfg in SECTOR_MAP.items():
        print(f"    → {sector_name}...", end=" ", flush=True)

        # Créations trend
        crea_trend = find_growth(crea, cfg['crea_kw'])
        # Défaillances trend
        defail_trend = find_growth(defail, cfg['defail_kw'])
        # CA trend (combine services + commerce)
        ca_trend = find_growth(ca_serv, cfg['ca_kw']) or find_growth(ca_comm, cfg['ca_kw'])

        # ── Score calculation ──
        # 1. Dynamisme créations (25%) — growth is good
        crea_score = 50  # neutral default
        if crea_trend:
            g = crea_trend['growth']
            crea_score = min(max((g + 20) / 40 * 100, 0), 100)

        # 2. Risque défaillances (25%) — INVERTED: growth is BAD
        defail_score = 50
        if defail_trend:
            g = defail_trend['growth']
            # Invert: if defaillances grow +30%, score = low
            defail_score = min(max(100 - (g + 10) / 40 * 100, 0), 100)

        # 3. Ratio santé (20%) — creations / defaillances
        ratio_score = 50
        ratio_value = None
        if crea_trend and defail_trend and defail_trend['current'] > 0:
            ratio_value = round(crea_trend['current'] / defail_trend['current'], 1)
            # Ratio > 10 = excellent, < 2 = danger
            ratio_score = min(max((ratio_value - 2) / 8 * 100, 0), 100)

        # 4. Tendance CA (15%)
        ca_score = 50
        if ca_trend:
            g = ca_trend['growth']
            ca_score = min(max((g + 10) / 30 * 100, 0), 100)

        # 5. Confiance conjoncturelle (15%)
        conf_score = 50
        if climat is not None and 'TITLE_FR' in climat.columns:
            climat_vals = climat.sort_values('TIME_PERIOD')['OBS_VALUE'].dropna()
            if len(climat_vals) > 0:
                latest_conf = float(climat_vals.iloc[-1])
                conf_score = min(max((latest_conf - 80) / 40 * 100, 0), 100)

        # Weighted total
        total_score = round(
            0.25 * crea_score +
            0.25 * defail_score +
            0.20 * ratio_score +
            0.15 * ca_score +
            0.15 * conf_score, 1
        )

        # Verdict
        if total_score >= 70:
            verdict = 'Très porteur'
            verdict_color = 'green'
        elif total_score >= 55:
            verdict = 'Porteur'
            verdict_color = 'blue'
        elif total_score >= 40:
            verdict = 'Prudence'
            verdict_color = 'orange'
        else:
            verdict = 'À éviter'
            verdict_color = 'red'

        # Signals
        signals = []
        if crea_trend and crea_trend['growth'] > 10:
            signals.append({'label': f"Créations en hausse ({crea_trend['growth']:+.0f}%)", 'type': 'positive'})
        elif crea_trend and crea_trend['growth'] < -5:
            signals.append({'label': f"Créations en baisse ({crea_trend['growth']:+.0f}%)", 'type': 'negative'})

        if defail_trend and defail_trend['growth'] > 15:
            signals.append({'label': f"⚠️ Défaillances en forte hausse ({defail_trend['growth']:+.0f}%)", 'type': 'negative'})
        elif defail_trend and defail_trend['growth'] < 0:
            signals.append({'label': f"Défaillances en baisse ({defail_trend['growth']:+.0f}%)", 'type': 'positive'})

        if ratio_value and ratio_value > 8:
            signals.append({'label': f"Ratio santé excellent ({ratio_value}:1)", 'type': 'positive'})
        elif ratio_value and ratio_value < 3:
            signals.append({'label': f"Ratio santé faible ({ratio_value}:1)", 'type': 'negative'})

        if ca_trend and ca_trend['growth'] > 10:
            signals.append({'label': f"Chiffre d'affaires en croissance ({ca_trend['growth']:+.0f}%)", 'type': 'positive'})

        result = {
            'sector': sector_name,
            'icon': cfg['icon'],
            'description': cfg['desc'],
            'score': total_score,
            'verdict': verdict,
            'verdict_color': verdict_color,
            'breakdown': {
                'creations': round(crea_score, 1),
                'defaillances': round(defail_score, 1),
                'ratio': round(ratio_score, 1),
                'ca': round(ca_score, 1),
                'confiance': round(conf_score, 1),
            },
            'details': {
                'crea_growth': crea_trend['growth'] if crea_trend else None,
                'crea_current': crea_trend['current'] if crea_trend else None,
                'defail_growth': defail_trend['growth'] if defail_trend else None,
                'defail_current': defail_trend['current'] if defail_trend else None,
                'ratio': ratio_value,
                'ca_growth': ca_trend['growth'] if ca_trend else None,
            },
            'signals': signals,
        }
        results.append(result)
        print(f"Score: {total_score} ({verdict})")

    # Sort by score descending
    results.sort(key=lambda x: x['score'], reverse=True)
    return results

def build_scoring_v2(years=7):
    """
    Improved scoring that properly handles different indicator types:
    - Défaillances hausse = NEGATIVE
    - CA/Production hausse = POSITIVE
    - Créations hausse = POSITIVE
    """
    datasets = {
        'ICA-2021-SERVICES': {'label': 'Chiffre d\'affaires Services', 'direction': 'positive'},
        'ICA-2021-COMMERCE': {'label': 'Chiffre d\'affaires Commerce', 'direction': 'positive'},
        'IPI-2021': {'label': 'Production industrielle', 'direction': 'positive'},
        'CREATIONS-ENTREPRISES': {'label': 'Créations d\'entreprises', 'direction': 'positive'},
        'DEFAILLANCES-ENTREPRISES': {'label': 'Défaillances', 'direction': 'negative'},
    }

    results = []
    for ds_id, cfg in datasets.items():
        df = filter_years(load_ds(ds_id), years)
        df = exclude_large_enterprises(df)
        if 'TITLE_FR' not in df.columns or 'OBS_VALUE' not in df.columns:
            continue

        for title in df['TITLE_FR'].unique()[:10]:
            vals = df[df['TITLE_FR'] == title].sort_values('TIME_PERIOD')['OBS_VALUE']
            trend = compute_trend(vals)
            if not trend:
                continue

            growth = trend['growth']
            cv = trend['cv']
            pct_vs_mean = trend['pct_vs_mean']

            # Score depends on direction
            if cfg['direction'] == 'positive':
                # Growth UP = good
                growth_s = min(max((growth + 10) / 30 * 100, 0), 100)
                level_s = min(max((pct_vs_mean + 20) / 40 * 100, 0), 100)
            else:
                # DEFAILLANCES: Growth UP = BAD
                growth_s = min(max(100 - (growth + 10) / 30 * 100, 0), 100)
                level_s = min(max(100 - (pct_vs_mean + 20) / 40 * 100, 0), 100)

            stab_s = min(max(100 - cv * 3, 0), 100)
            score = round(0.4 * growth_s + 0.35 * level_s + 0.25 * stab_s, 1)

            # Signals
            signals = []
            is_defail = cfg['direction'] == 'negative'

            if trend['slope'] > 0.3:
                if is_defail:
                    signals.append({'icon': '⚠️', 'label': 'Hausse des défaillances', 'detail': f"+{trend['slope']:.1f}/mois", 'type': 'negative'})
                else:
                    signals.append({'icon': '📈', 'label': 'Tendance haussière', 'detail': f"+{trend['slope']:.1f}/mois", 'type': 'positive'})
            elif trend['slope'] < -0.3:
                if is_defail:
                    signals.append({'icon': '✅', 'label': 'Baisse des défaillances', 'detail': f"{trend['slope']:.1f}/mois", 'type': 'positive'})
                else:
                    signals.append({'icon': '📉', 'label': 'Tendance baissière', 'detail': f"{trend['slope']:.1f}/mois", 'type': 'negative'})

            if cv < 5:
                signals.append({'icon': '🛡️', 'label': 'Très stable', 'detail': f"CV {cv:.0f}%", 'type': 'positive'})
            elif cv > 20:
                signals.append({'icon': '⚡', 'label': 'Très volatile', 'detail': f"CV {cv:.0f}%", 'type': 'negative'})

            results.append({
                'dataset': cfg['label'],
                'serie': clean_label(title),
                'score': score,
                'last': trend['current'],
                'slope': trend['slope'],
                'cv': trend['cv'],
                'growth': trend['growth'],
                'direction': cfg['direction'],
                'signals': signals,
            })

    results.sort(key=lambda x: x['score'], reverse=True)
    return results

# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
DATASETS_USED = [
    'CLIMAT-AFFAIRES', 'CNA-2020-PIB', 'IPI-2021',
    'CREATIONS-ENTREPRISES', 'DEFAILLANCES-ENTREPRISES',
    'ENQ-CONJ-ACT-IND', 'ENQ-CONJ-SERV', 'ENQ-CONJ-COM-DET', 'ENQ-CONJ-IND-BAT',
    'ICA-2021-SERVICES', 'ICA-2021-COMMERCE',
]

def main():
    out = os.path.join(os.path.dirname(__file__), 'public', 'data')
    os.makedirs(out, exist_ok=True)

    print("=" * 60)
    print("  INSEE PME Analysis — Data Builder v2")
    print("=" * 60)

    steps = [
        ('climat.json', build_climat),
        ('pib.json', build_pib),
        ('production.json', build_production),
        ('entreprises.json', build_entreprises),
        ('sectors.json', build_sectors),
        ('pme_analysis.json', build_pme_analysis),
        ('scoring.json', build_scoring_v2),
    ]

    for fname, builder in steps:
        print(f"\n▸ Building {fname}...")
        try:
            data = builder()
            path = os.path.join(out, fname)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, default=safe_json)
            size = os.path.getsize(path) / 1024
            print(f"  ✓ Saved {fname} ({size:.0f} KB)")
        except Exception as e:
            import traceback
            print(f"  ✗ Error: {e}")
            traceback.print_exc()

    # Meta
    meta = {
        'built_at': str(pd.Timestamp.now()),
        'version': '2.0-pme',
        'datasets_used': DATASETS_USED,
        'methodology': {
            'scoring_weights': {
                'dynamisme_creations': '25%',
                'risque_defaillances': '25% (inversé)',
                'ratio_sante': '20%',
                'tendance_ca': '15%',
                'confiance': '15%',
            },
            'pme_filter': 'Exclusion séries 250+ salariés, ETI, grandes entreprises',
        }
    }
    with open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  Done! Files saved to {out}/")
    print(f"{'=' * 60}")

if __name__ == '__main__':
    main()
