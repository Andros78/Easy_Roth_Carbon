# -*- mode: python ; coding: utf-8 -*-
"""
Spec PyInstaller commun Mac / Windows.

    pyinstaller EasyRothC.spec --noconfirm

Résultat :
  - macOS   : dist/EasyRothC.app
  - Windows : dist/EasyRothC/EasyRothC.exe (dossier complet à distribuer)

Le config.txt n'est volontairement pas embarqué : au premier lancement,
l'application crée ~/Documents/EasyRothC/config/config.txt avec les valeurs
par défaut (app_paths.DEFAULT_CONFIG) et y copie input_data/example.xlsx.
"""
import sys

APP_NAME = 'EasyRothC'
VERSION = '1.0.0'

a = Analysis(
    ['gui.py'],
    pathex=[],
    binaries=[],
    datas=[('input_data/example.xlsx', 'input_data')],
    # pandas charge openpyxl dynamiquement pour read_excel / to_excel
    hiddenimports=['openpyxl'],
    hookspath=[],
    hooksconfig={'matplotlib': {'backends': ['Agg']}},
    runtime_hooks=[],
    # modules lourds inutiles, parfois présents dans un environnement conda
    excludes=['IPython', 'jupyter', 'notebook', 'pytest', 'scipy', 'geopandas',
              'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'sphinx'],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    strip=False,
    upx=False,
    console=False,  # application fenêtrée (pas de terminal)
    argv_emulation=False,
    target_arch=None,  # architecture de la machine de build (arm64 ou x86_64)
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name=f'{APP_NAME}.app',
        icon=None,
        bundle_identifier='org.easyrothc.app',
        version=VERSION,
        info_plist={
            'CFBundleDisplayName': 'Easy RothC',
            'CFBundleShortVersionString': VERSION,
            'NSHighResolutionCapable': True,
            'LSMinimumSystemVersion': '11.0',
        },
    )
