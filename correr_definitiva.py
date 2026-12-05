"""Corrida definitiva del final, de punta a punta y sin intervención (dejarla corriendo de noche).

Uso (desde la raíz del repo):  python correr_definitiva.py

Corre en orden y se detiene si un paso falla:
  1. etapa7_modelos.py completo     -> caché de mapas + 5 folds (E3, E4, E5, E6 y las variantes _cv)
  2. etapa9_importancia.py ablacion -> E7: importancia por familia (usa los RF de cada fold del paso 1)
  3. etapa8_resultados.py           -> estadística (Wilcoxon + Holm, bootstrap) y figuras del informe
  4. etapa7_modelos.py final        -> modelos con todos los pacientes, para la interfaz
Todo lo que imprime cada paso queda también en results/final/corrida_definitiva.log.
Mientras corre, Windows no entra en suspensión (la pantalla sí se puede apagar).
"""
import os
import subprocess
import sys
import time

PASOS = [
    ["etapa7_modelos.py", "completo"],
    ["etapa9_importancia.py", "ablacion"],
    ["etapa8_resultados.py"],
    ["etapa7_modelos.py", "final"],
]
LOG = "results/final/corrida_definitiva.log"


def no_suspender():
    """En Windows pide al sistema que no se suspenda mientras este proceso siga vivo (no requiere admin)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    no_suspender()
    t_total = time.time()
    with open(LOG, "a", encoding="utf-8") as log:
        for paso in PASOS:
            t0 = time.time()
            cabecera = f"\n===== {' '.join(paso)} | inicio {time.strftime('%d/%m %H:%M')} ====="
            print(cabecera, flush=True)
            log.write(cabecera + "\n")
            # -u: salida sin buffer, para ver el avance en vivo; se copia línea por línea al log
            # PYTHONIOENCODING: en Windows, sin esto los acentos de la salida llegan rotos al log
            entorno = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.Popen([sys.executable, "-u", *paso], stdout=subprocess.PIPE, env=entorno,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for linea in proc.stdout:
                print(linea, end="", flush=True)
                log.write(linea)
                log.flush()
            proc.wait()
            fin = f"===== {' '.join(paso)} | {(time.time() - t0) / 60:.1f} min | código {proc.returncode} ====="
            print(fin, flush=True)
            log.write(fin + "\n")
            if proc.returncode != 0:
                print("Falló este paso: la corrida se detiene acá. El error completo está en el log.")
                sys.exit(proc.returncode)
        resumen = f"\nTODO OK en {(time.time() - t_total) / 3600:.1f} h"
        print(resumen)
        log.write(resumen + "\n")
