"""Freno para lo que ya se mudó a otro repositorio.

    python scripts/movido.py              # ¿alguien cambió aquí algo que ya se mudó? Dice a dónde ir
    python scripts/movido.py --sellar     # después de reemplazar la copia por una versión nueva del destino

La lista está en movido.json. La copia de aquí sigue funcionando para quien la usa, pero no se edita: un arreglo hecho
aquí no llega a los demás y se pierde en la siguiente copia. Solo biblioteca estándar.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
LISTA = RAIZ / "movido.json"


def archivos(patrones):
    """Versionados y nuevos que caen en los patrones, sin cachés ni lo que Git ignora."""
    salida = subprocess.check_output(["git", "-C", str(RAIZ), "ls-files", "-coz", "--exclude-standard", "--", *patrones])
    return sorted({r for r in salida.decode("utf-8").split("\0") if r and (RAIZ / r).is_file()})


def huella(ruta):
    return hashlib.sha256((RAIZ / ruta).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sellar", action="store_true")
    sellar = p.parse_args().sellar
    lista = json.loads(LISTA.read_text(encoding="utf-8"))
    cambios = 0
    for grupo in lista["mudado"]:
        ahora = {r: huella(r) for r in archivos(grupo["rutas"])}
        if sellar:
            grupo["sha256"] = ahora
            continue
        distintos = sorted(r for r in ahora.keys() | grupo["sha256"].keys() if ahora.get(r) != grupo["sha256"].get(r))
        if distintos:
            cambios += len(distintos)
            print(f"\n✗ {grupo['que']} ya no se cambia aquí. Hazlo en:\n  {grupo['destino']}\n  Archivos:")
            print("".join(f"    {r}\n" for r in distintos[:20]) + f"  {grupo['aqui']}")
            print(f"::error title=Esto se mudó::{grupo['que']} se cambia en {grupo['destino']}")
    if sellar:
        LISTA.write_text(json.dumps(lista, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("Sellado:", sum(len(g["sha256"]) for g in lista["mudado"]), "archivos")
    elif cambios:
        print("\nSi de verdad reemplazaste la copia por una versión del destino, corre: python scripts/movido.py --sellar")
        sys.exit(1)
    else:
        print(f"En orden: {sum(len(g['sha256']) for g in lista['mudado'])} archivos mudados, ninguno cambiado aquí")


if __name__ == "__main__":
    for flujo in (sys.stdout, sys.stderr):
        flujo.reconfigure(encoding="utf-8")
    main()
