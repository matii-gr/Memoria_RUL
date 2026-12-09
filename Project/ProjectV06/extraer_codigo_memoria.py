"""Extrae de RULv06.ipynb los fragmentos de código que muestra el Anexo A de la memoria.

Uso (desde Project/ProjectV06):  python extraer_codigo_memoria.py

Escribe un archivo .py por fragmento en Memoria/Codigo/, que el anexo incluye con
\\lstinputlisting. Así el anexo muestra exactamente el código que se ejecutó. Volver a
ejecutar este script si cambia alguna de esas funciones o clases en el notebook.
"""
import json
import os
import re

NOTEBOOK = "RULv06.ipynb"
DESTINO = os.path.join("..", "..", "Memoria", "Codigo")

# (archivo de salida, línea con que empieza el fragmento en el notebook)
FRAGMENTOS = [
    ("ventanas.py", "def _window_starts("),
    ("atencion.py", "class TemporalAttention("),
    ("rulnet.py", "class RULNet("),
    ("perdida.py", "class AsymmetricMSELoss("),
    ("entrenamiento.py", "def run("),
]

# Caracteres que el paquete listings de LaTeX no acepta y su reemplazo (las tildes y la eñe
# sí las acepta, porque main.tex las declara en la opción literate)
REEMPLAZOS = {"·": "*", "→": "->", "×": "x", "—": "-", "–": "-", "≤": "<=", "≥": ">="}


def fragmento(lineas, inicio):
    """Devuelve la definición (función o clase) que empieza en `inicio`, hasta la siguiente
    línea de nivel superior que no esté en blanco."""
    i = next(k for k, l in enumerate(lineas) if l.startswith(inicio))
    j = i + 1
    while j < len(lineas) and (lineas[j] == "" or lineas[j][0] in " \t#" or lineas[j].startswith(")")):
        # Un comentario en la columna 0 seguido de otra definición marca el final
        if lineas[j].startswith("#") and j + 1 < len(lineas) and not lineas[j + 1].startswith(" "):
            break
        j += 1
    bloque = lineas[i:j]
    while bloque and bloque[-1].strip() == "":                 # sin líneas vacías al final
        bloque.pop()
    # En el notebook los comentarios al final de línea están alineados en una columna lejana;
    # en el ancho de una página eso parte cada línea en dos. Se deja un solo par de espacios
    # antes del comentario (solo fuera de las cadenas de texto, que no contienen " # ").
    bloque = [re.sub(r"(\S)\s{3,}(# )", r"\1  \2", l) for l in bloque]
    texto = "\n".join(bloque) + "\n"
    for a, b in REEMPLAZOS.items():
        texto = texto.replace(a, b)
    return texto


nb = json.load(open(NOTEBOOK, encoding="utf-8"))
codigo = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
lineas = codigo.split("\n")

os.makedirs(DESTINO, exist_ok=True)
for archivo, inicio in FRAGMENTOS:
    texto = fragmento(lineas, inicio)
    raros = sorted({c for c in texto if ord(c) > 127} - set("áéíóúÁÉÍÓÚñÑüÜ"))
    assert not raros, f"{archivo}: caracteres no admitidos por listings: {raros}"
    with open(os.path.join(DESTINO, archivo), "w", encoding="utf-8") as fh:
        fh.write(texto)
    print(f"{archivo}: {texto.count(chr(10))} líneas")
