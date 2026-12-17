"""
install_models.py -- registers manually downloaded GGUF files in Ollama.

1) Download the three GGUF files (links in README / below) and put them in the
   "models" folder next to this script.
2) Open this file in Spyder and press F5.

It creates the Ollama models qwen2.5:1.5b, qwen2.5:3b and qwen2.5:7b, which are
the names agent_trace.py expects. Each model takes about a minute.
After it finishes, the GGUF files in "models" can be deleted (Ollama keeps its own copy).

Download links (Q4_K_M quantisation, instruct versions):
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
  https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
"""
# ==========================================================================
#                          SETTINGS  (edit here, then press F5)
# ==========================================================================
# Folder containing the downloaded .gguf files ("" = the "models" folder next to this script)
MODELS_DIR = ""

# GGUF file name  ->  name to register in Ollama (do not change the names on the right)
FILES = {
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": "qwen2.5:1.5b",
    "qwen2.5-3b-instruct-q4_k_m.gguf":   "qwen2.5:3b",
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf":   "qwen2.5:7b",
}

# Path to ollama.exe. Leave "ollama" unless you get "ollama not found"; then use e.g.
# r"C:\Users\<you>\AppData\Local\Programs\Ollama\ollama.exe"
OLLAMA_EXE = "ollama"
# ==========================================================================

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Qwen2.5 chat template (same as Ollama's official qwen2.5 template, without tool calling)
TEMPLATE = '''{{- if .Messages }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
<|im_start|>{{ .Role }}
{{ .Content }}{{ if not $last }}<|im_end|>
{{ else if eq .Role "user" }}<|im_end|>
<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}'''

MIN_SIZE_MB = {"qwen2.5:1.5b": 900, "qwen2.5:3b": 1800, "qwen2.5:7b": 4000}


def find_file(folder, name):
    """Case-insensitive match, so a renamed download still works."""
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.lower() == name.lower():
            return os.path.join(folder, f)
    return None


def main():
    folder = MODELS_DIR or os.path.join(HERE, "models")
    print(f"Looking for GGUF files in: {folder}\n")
    try:
        subprocess.run([OLLAMA_EXE, "--version"], capture_output=True, check=True, timeout=30)
    except Exception:  # noqa: BLE001
        print("ERROR: 'ollama' was not found. Make sure Ollama is installed and running,")
        print("or set OLLAMA_EXE at the top of this file to the full path of ollama.exe.")
        return

    done, missing = [], []
    for fname, mname in FILES.items():
        path = find_file(folder, fname)
        if path is None:
            missing.append(fname)
            print(f"[skip] {fname} not found")
            continue
        size_mb = os.path.getsize(path) / 1e6
        if size_mb < MIN_SIZE_MB[mname]:
            print(f"[skip] {fname} is only {size_mb:.0f} MB -- the download looks incomplete. Download it again.")
            missing.append(fname)
            continue
        mf = os.path.join(folder, f"Modelfile_{mname.replace(':', '_')}")
        with open(mf, "w", encoding="utf-8") as f:
            f.write(f'FROM "{path.replace(os.sep, "/")}"\n\nTEMPLATE """{TEMPLATE}"""\n\n'
                    'PARAMETER stop "<|im_start|>"\nPARAMETER stop "<|im_end|>"\n')
        print(f"[....] creating {mname} from {fname} ({size_mb / 1000:.2f} GB) -- please wait")
        r = subprocess.run([OLLAMA_EXE, "create", mname, "-f", mf], capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[ OK ] {mname}")
            done.append(mname)
        else:
            print(f"[FAIL] {mname}:\n{(r.stderr or r.stdout).strip()[-800:]}")

    print("\nInstalled now:", ", ".join(done) or "none")
    if missing:
        print("Still missing:", ", ".join(missing))
        print("Download them (links at the top of this file) into:", folder)
    r = subprocess.run([OLLAMA_EXE, "list"], capture_output=True, text=True)
    print("\nollama list:\n" + r.stdout)
    if not missing and len(done) == len(FILES):
        print("All three models are ready. Open agent_trace.py and press F5.")


if __name__ == "__main__":
    main()
