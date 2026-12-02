"""
Gestion des chemins et de la configuration, indépendante du dossier courant.

- En développement (python gui.py) : le dossier de travail est la racine du projet,
  comme avant (config/, input_data/, output_data/).
- En exécutable (PyInstaller, Mac ou Windows) : le bundle est en lecture seule et,
  sur Mac, le dossier courant vaut "/" au double-clic. Le dossier de travail est
  donc ~/Documents/EasyRothC, créé au premier lancement avec la config et
  l'exemple fournis dans le bundle.
"""
import ast
import os
import shutil
import sys
from pprint import pformat

APP_NAME = "EasyRothC"

DEFAULT_CONFIG = {
    'HOME': '',
    'input_data': 'input_data/',
    'output_data': 'output_data/',
    'excel_file': 'example.xlsx',
    'excel_sheet': 'example',
    'output_folder': 'example',
    'nbr_year': '100',
    'mode': 'RothC_26.3',
    'init_mode': 'spin',
    'init_set_soc': None,
    'swc': '0',
    'swc_reset_month': 1,
    'SHOW': 0,
    'rmf_min': 0.2,
    'decomp_params': [10, 0.3, 0.66, 0.02],
    'decomp_ratio': [0.46, 0.54],
    'fym_ratio': [0.49, 0.49, 0.02],
}


def is_frozen():
    return getattr(sys, 'frozen', False)


def bundle_dir():
    """Dossier des ressources fournies avec l'application (lecture seule)."""
    if is_frozen():
        return getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def workspace_dir():
    """Dossier où l'utilisateur trouve config, données d'entrée et résultats."""
    if is_frozen():
        return os.path.join(os.path.expanduser('~'), 'Documents', APP_NAME)
    return os.path.dirname(os.path.abspath(__file__))


def config_path():
    return os.path.join(workspace_dir(), 'config', 'config.txt')


def input_dir():
    return os.path.join(workspace_dir(), 'input_data')


def output_dir():
    return os.path.join(workspace_dir(), 'output_data')


def ensure_workspace():
    """Crée le dossier de travail et y copie config + exemple s'ils n'existent pas."""
    ws = workspace_dir()
    for d in (os.path.dirname(config_path()), input_dir(), output_dir()):
        os.makedirs(d, exist_ok=True)

    src_config = os.path.join(bundle_dir(), 'config', 'config.txt')
    if not os.path.exists(config_path()):
        if os.path.exists(src_config):
            shutil.copyfile(src_config, config_path())
        else:
            save_config(DEFAULT_CONFIG)

    src_example = os.path.join(bundle_dir(), 'input_data', 'example.xlsx')
    dst_example = os.path.join(input_dir(), 'example.xlsx')
    if os.path.exists(src_example) and not os.path.exists(dst_example):
        shutil.copyfile(src_example, dst_example)
    return ws


def load_config(path=None):
    """Lit config.txt (dictionnaire Python littéral) sans exécuter de code."""
    path = path or config_path()
    with open(path, 'r', encoding='utf-8') as f:
        cfg = ast.literal_eval(f.read())
    merged = dict(DEFAULT_CONFIG)
    merged.update(cfg)
    return merged


def save_config(cfg, path=None):
    path = path or config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(pformat(cfg, sort_dicts=False, width=100) + '\n')


def resolve_input(excel_file):
    """Chemin absolu du fichier Excel : tel quel s'il est absolu, sinon dans input_data/."""
    if os.path.isabs(excel_file):
        return excel_file
    return os.path.join(input_dir(), excel_file)


def open_in_file_manager(path):
    """Ouvre un dossier ou un fichier avec l'application par défaut du système."""
    import subprocess
    if sys.platform == 'darwin':
        subprocess.Popen(['open', path])
    elif sys.platform.startswith('win'):
        os.startfile(path)  # noqa: S606 (Windows uniquement)
    else:
        subprocess.Popen(['xdg-open', path])
