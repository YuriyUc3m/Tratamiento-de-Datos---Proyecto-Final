"""Utilidades para cargar el dataset CORDIS H2020 y construir la variable objetivo.

Los ficheros de datos NO se suben al repositorio: se leen desde una ruta local.
"""
import ast
import pandas as pd


def load_scivoc(path):
    """Lee SciVocCodes.xlsx y devuelve un DataFrame con la ruta jerárquica ya parseada.

    Nota: 3 filas tienen `code` vacío y `full_code` con barra final (p. ej. '/23/').
    Son huecos del fichero; nunca coinciden con un código de proyecto, así que se
    ignoran al construir el diccionario código -> ruta.
    """
    sv = pd.read_excel(path)
    sv["path"] = sv["full_code"].apply(lambda s: [int(t) for t in s.strip("/").split("/")])
    sv["level"] = sv["path"].apply(len)
    return sv


def build_code_maps(sv):
    """Devuelve (code2path, code2title). Usa la columna `code` (descarta los 3 NaN)."""
    valid = sv.dropna(subset=["code"]).copy()
    valid["code"] = valid["code"].astype(int)
    code2path = dict(zip(valid["code"], valid["path"]))
    code2title = dict(zip(valid["code"], valid["title"]))
    return code2path, code2title


def parse_codes(s):
    """'[155, 56306972, 325]' -> [155, 56306972, 325]; NaN -> []."""
    return ast.literal_eval(s) if isinstance(s, str) else []


def ancestor_at_level(code, level, code2path):
    """Ancestro de `code` en el nivel `level` (1-indexado) o None si no llega a ese nivel."""
    p = code2path.get(code)
    if p is None or len(p) < level:
        return None
    return p[level - 1]


def first_valid_label(codes, level, code2path):
    """Primer código (en el orden original) con ancestro válido en `level`."""
    for c in codes:
        a = ancestor_at_level(c, level, code2path)
        if a is not None:
            return a
    return None


def first_valid_pair(codes, code2path):
    """(raíz nivel 1, ancestro nivel 2) del primer término que llega al nivel 2; (None, None) si no hay."""
    for c in codes:
        p = code2path.get(c)
        if p is not None and len(p) >= 2:
            return p[0], p[1]
    return None, None


def load_dataset(projects_path, scivoc_path):
    """Carga projects.xlsx y añade columnas: codes, y1, y2 (etiquetas nivel 1 y 2),
    n_l2 (nº de ancestros distintos de nivel 2), y nombres legibles."""
    sv = load_scivoc(scivoc_path)
    code2path, code2title = build_code_maps(sv)
    df = pd.read_excel(projects_path)
    df["codes"] = df["euroSciVocCode"].apply(parse_codes)
    # y2 = ancestro de nivel 2 del primer término válido; y1 = raíz de ESE mismo término,
    # de modo que ambas etiquetas son coherentes entre sí (y1 es el padre de y2).
    pairs = df["codes"].apply(lambda cs: first_valid_pair(cs, code2path))
    df["y2"] = pairs.apply(lambda p: p[1])
    df["y1"] = pairs.apply(lambda p: p[0])
    df["all_l2"] = df["codes"].apply(
        lambda cs: sorted({a for a in (ancestor_at_level(c, 2, code2path) for c in cs) if a is not None})
    )
    df["all_l1"] = df["codes"].apply(
        lambda cs: sorted({a for a in (ancestor_at_level(c, 1, code2path) for c in cs) if a is not None})
    )
    df["y2_name"] = df["y2"].map(code2title)
    df["y1_name"] = df["y1"].map(code2title)
    return df, sv, code2path, code2title
