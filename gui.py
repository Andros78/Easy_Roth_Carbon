"""
Interface graphique Easy RothC (Tkinter).

Lancement :
    python gui.py               # fenêtre
    python gui.py --selftest    # lance l'exemple sans fenêtre (utilisé par la CI)

Les paramètres principaux se règlent dans la fenêtre ; les hyper-paramètres
(rmf_min, decomp_params, decomp_ratio, fym_ratio) restent dans config.txt
(bouton « Paramètres avancés »). Les choix de la fenêtre sont enregistrés
dans config.txt à chaque lancement.
"""
import os
import queue
import sys
import threading
import traceback
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # pas de fenêtre matplotlib : les graphiques sont enregistrés en PNG

import app_paths  # noqa: E402

MODES = ['RothC_26.3', 'RothC_10_N']
INIT_MODES = ['spin', 'weihermuller', 'set']
OUTPUT_NAME = "results_RothC_26_3_v2_C"


# --------------------------------------------------------------------------- calcul
def run_simulation(cfg, log=print):
    """Lance RothC avec la configuration `cfg`. Renvoie le dossier de résultats."""
    from RothC import RothCModel_C  # import tardif : pandas/numpy sont longs à charger

    input_file = app_paths.resolve_input(cfg['excel_file'])
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Fichier d'entrée introuvable : {input_file}")

    output_folder = os.path.join(app_paths.output_dir(), cfg['output_folder'])
    if os.path.exists(output_folder):
        output_folder = f"{output_folder}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        log(f"Le dossier existe déjà, résultats dans : {output_folder}")
    os.makedirs(output_folder)
    output_folder += os.sep

    init_set_soc = list(cfg['init_set_soc']) if cfg['init_mode'] == 'set' else None

    log(f"Lecture de {input_file} (feuille « {cfg['excel_sheet']} »)…")
    model = RothCModel_C(
        time_fact=12,
        excel_file=input_file,
        excel_sheet=cfg['excel_sheet'],
        output_yearly_name=output_folder + OUTPUT_NAME + "_year",
        output_monthly_name=output_folder + OUTPUT_NAME + "_month",
        n_year=int(cfg['nbr_year']),
        init_mode=cfg['init_mode'],
        mode=cfg.get('mode', 'RothC_26.3'),
        init_set_soc=init_set_soc,
        output_folder=output_folder,
        rmf_min=float(cfg['rmf_min']),
        decomp_params=cfg['decomp_params'],
        decomp_ratio=cfg['decomp_ratio'],
        fym_ratio=cfg['fym_ratio'],
        swc_init=float(cfg['swc']),
        swc_reset_month=cfg.get('swc_reset_month', 1),
    )
    if model.spin_converged is False:
        log("ATTENTION : le spin-up n'a pas convergé, les pools initiaux ne sont pas "
            "à l'équilibre (voir journal.txt).")
    log(f"Simulation sur {cfg['nbr_year']} ans…")
    model.run()
    log("Simulation terminée.")
    return output_folder


# --------------------------------------------------------------------------- fenêtre
class _QueueWriter:
    """Redirige print() (stdout/stderr) vers la zone de journal de la fenêtre."""

    def __init__(self, q):
        self.q = q

    def write(self, text):
        if text:
            self.q.put(('log', text))

    def flush(self):
        pass


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.root = root
        self.queue = queue.Queue()
        self.running = False
        self.last_output = None

        root.title("Easy RothC")
        root.minsize(640, 520)

        app_paths.ensure_workspace()
        try:
            self.cfg = app_paths.load_config()
        except Exception as e:  # config illisible : on repart des valeurs par défaut
            self.cfg = dict(app_paths.DEFAULT_CONFIG)
            self._startup_error = f"config.txt illisible ({e}), valeurs par défaut utilisées.\n"
        else:
            self._startup_error = ""

        self.v_file = tk.StringVar(value=app_paths.resolve_input(self.cfg['excel_file']))
        self.v_sheet = tk.StringVar(value=self.cfg['excel_sheet'])
        self.v_out = tk.StringVar(value=self.cfg['output_folder'])
        self.v_years = tk.StringVar(value=str(self.cfg['nbr_year']))
        self.v_mode = tk.StringVar(value=self.cfg.get('mode', 'RothC_26.3'))
        self.v_init = tk.StringVar(value=self.cfg['init_mode'])
        soc = self.cfg.get('init_set_soc')
        self.v_soc = tk.StringVar(value=", ".join(str(x) for x in soc) if soc else "")
        self.v_swc = tk.StringVar(value=str(self.cfg['swc']))
        rm = self.cfg.get('swc_reset_month', 1)
        self.v_reset = tk.StringVar(value="aucun" if rm is None else str(rm))

        frm = ttk.Frame(root, padding=12)
        frm.grid(sticky='nsew')
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(frm, text="Fichier Excel").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Entry(frm, textvariable=self.v_file).grid(row=r, column=1, sticky='ew', padx=6)
        ttk.Button(frm, text="Parcourir…", command=self.browse).grid(row=r, column=2)

        r += 1
        ttk.Label(frm, text="Feuille").grid(row=r, column=0, sticky='w', pady=3)
        self.cb_sheet = ttk.Combobox(frm, textvariable=self.v_sheet)
        self.cb_sheet.grid(row=r, column=1, sticky='ew', padx=6)

        r += 1
        ttk.Label(frm, text="Nom du dossier de résultats").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Entry(frm, textvariable=self.v_out).grid(row=r, column=1, sticky='ew', padx=6)

        r += 1
        ttk.Label(frm, text="Nombre d'années").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Spinbox(frm, from_=1, to=1000, textvariable=self.v_years, width=8).grid(
            row=r, column=1, sticky='w', padx=6)

        r += 1
        ttk.Label(frm, text="Version du modèle").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Combobox(frm, textvariable=self.v_mode, values=MODES, state='readonly', width=16).grid(
            row=r, column=1, sticky='w', padx=6)

        r += 1
        ttk.Label(frm, text="Initialisation").grid(row=r, column=0, sticky='w', pady=3)
        cb_init = ttk.Combobox(frm, textvariable=self.v_init, values=INIT_MODES, state='readonly', width=16)
        cb_init.grid(row=r, column=1, sticky='w', padx=6)
        cb_init.bind('<<ComboboxSelected>>', lambda e: self._toggle_soc())

        r += 1
        ttk.Label(frm, text="Pools initiaux (mode set)\nDPM, RPM, HUM, BIO, IOM").grid(
            row=r, column=0, sticky='w', pady=3)
        self.e_soc = ttk.Entry(frm, textvariable=self.v_soc)
        self.e_soc.grid(row=r, column=1, sticky='ew', padx=6)

        r += 1
        ttk.Label(frm, text="Déficit hydrique initial (mm, ≤ 0)").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Entry(frm, textvariable=self.v_swc, width=10).grid(row=r, column=1, sticky='w', padx=6)

        r += 1
        ttk.Label(frm, text="Mois de retour à la\ncapacité au champ").grid(row=r, column=0, sticky='w', pady=3)
        ttk.Combobox(frm, textvariable=self.v_reset, width=8, state='readonly',
                     values=["aucun"] + [str(m) for m in range(1, 13)]).grid(row=r, column=1, sticky='w', padx=6)

        r += 1
        btns = ttk.Frame(frm)
        btns.grid(row=r, column=0, columnspan=3, sticky='ew', pady=(10, 6))
        self.b_run = ttk.Button(btns, text="Lancer la simulation", command=self.start)
        self.b_run.pack(side='left')
        self.b_open = ttk.Button(btns, text="Ouvrir les résultats", command=self.open_results, state='disabled')
        self.b_open.pack(side='left', padx=6)
        ttk.Button(btns, text="Paramètres avancés", command=self.open_config).pack(side='right')
        ttk.Button(btns, text="Dossier de travail",
                   command=lambda: app_paths.open_in_file_manager(app_paths.workspace_dir())).pack(side='right', padx=6)

        r += 1
        self.progress = ttk.Progressbar(frm, mode='indeterminate')
        self.progress.grid(row=r, column=0, columnspan=3, sticky='ew')

        r += 1
        frm.rowconfigure(r, weight=1)
        self.txt = tk.Text(frm, height=12, wrap='word', state='disabled')
        self.txt.grid(row=r, column=0, columnspan=3, sticky='nsew', pady=(6, 0))
        sb = ttk.Scrollbar(frm, command=self.txt.yview)
        sb.grid(row=r, column=3, sticky='ns', pady=(6, 0))
        self.txt['yscrollcommand'] = sb.set

        self._toggle_soc()
        self.refresh_sheets()
        self.log(self._startup_error + f"Dossier de travail : {app_paths.workspace_dir()}\n")
        self.root.after(100, self._poll)

    # -- helpers
    def log(self, text):
        self.txt['state'] = 'normal'
        self.txt.insert('end', text)
        self.txt.see('end')
        self.txt['state'] = 'disabled'

    def _toggle_soc(self):
        self.e_soc['state'] = 'normal' if self.v_init.get() == 'set' else 'disabled'

    def browse(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Choisir le fichier d'entrée",
            initialdir=app_paths.input_dir(),
            filetypes=[("Excel", "*.xlsx *.xls"), ("Tous les fichiers", "*.*")])
        if path:
            self.v_file.set(path)
            self.v_out.set(os.path.splitext(os.path.basename(path))[0])
            self.refresh_sheets()

    def refresh_sheets(self):
        path = self.v_file.get()
        if not os.path.exists(path):
            self.cb_sheet['values'] = []
            return
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True)
            sheets = wb.sheetnames
            wb.close()
        except Exception as e:
            self.log(f"Impossible de lire les feuilles de {path} : {e}\n")
            return
        self.cb_sheet['values'] = sheets
        if self.v_sheet.get() not in sheets and sheets:
            self.v_sheet.set(sheets[0])

    def open_config(self):
        app_paths.open_in_file_manager(app_paths.config_path())

    def open_results(self):
        if self.last_output:
            app_paths.open_in_file_manager(self.last_output)

    def collect(self):
        """Lit et valide les champs ; renvoie la config ou lève ValueError."""
        try:
            cfg = app_paths.load_config()  # relit les paramètres avancés éventuellement modifiés
        except Exception as e:
            raise ValueError(f"config.txt illisible : {e}")

        path = self.v_file.get().strip()
        if not os.path.exists(path):
            raise ValueError("Choisissez un fichier Excel existant.")
        # chemin relatif si le fichier est dans input_data/, pour garder une config portable
        if os.path.normcase(os.path.dirname(os.path.abspath(path))) == os.path.normcase(app_paths.input_dir()):
            path = os.path.basename(path)
        cfg['excel_file'] = path

        if not self.v_sheet.get().strip():
            raise ValueError("Choisissez une feuille.")
        cfg['excel_sheet'] = self.v_sheet.get().strip()

        out = self.v_out.get().strip()
        if not out or any(c in out for c in '/\\:'):
            raise ValueError("Nom de dossier de résultats invalide.")
        cfg['output_folder'] = out

        try:
            years = int(self.v_years.get())
            assert years > 0
        except (ValueError, AssertionError):
            raise ValueError("Le nombre d'années doit être un entier positif.")
        cfg['nbr_year'] = str(years)

        cfg['mode'] = self.v_mode.get()
        cfg['init_mode'] = self.v_init.get()
        if cfg['init_mode'] == 'set':
            try:
                soc = [float(x) for x in self.v_soc.get().replace(';', ',').split(',') if x.strip()]
            except ValueError:
                soc = []
            if len(soc) != 5:
                raise ValueError("Mode set : entrez 5 valeurs séparées par des virgules (DPM, RPM, HUM, BIO, IOM).")
            cfg['init_set_soc'] = soc

        try:
            swc = float(self.v_swc.get().replace(',', '.'))
            assert swc <= 0
        except (ValueError, AssertionError):
            raise ValueError("Le déficit hydrique initial doit être un nombre ≤ 0.")
        cfg['swc'] = str(swc)

        reset = self.v_reset.get()
        cfg['swc_reset_month'] = None if reset == "aucun" else int(reset)
        cfg['SHOW'] = 0
        return cfg

    # -- exécution
    def start(self):
        from tkinter import messagebox
        if self.running:
            return
        try:
            cfg = self.collect()
        except ValueError as e:
            messagebox.showerror("Paramètres invalides", str(e))
            return
        try:
            app_paths.save_config(cfg)
        except OSError as e:
            self.log(f"Impossible d'enregistrer config.txt : {e}\n")

        self.running = True
        self.b_run['state'] = 'disabled'
        self.b_open['state'] = 'disabled'
        self.progress.start(12)
        self.log("\n" + "-" * 60 + "\n")
        threading.Thread(target=self._worker, args=(cfg,), daemon=True).start()

    def _worker(self, cfg):
        writer = _QueueWriter(self.queue)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = writer
        try:
            out = run_simulation(cfg, log=lambda m: writer.write(m + "\n"))
            self.queue.put(('done', out))
        except Exception as e:
            writer.write(traceback.format_exc())
            self.queue.put(('error', str(e)))
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    def _poll(self):
        from tkinter import messagebox
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == 'log':
                    self.log(payload)
                else:
                    self.running = False
                    self.progress.stop()
                    self.b_run['state'] = 'normal'
                    if kind == 'done':
                        self.last_output = payload
                        self.b_open['state'] = 'normal'
                        self.log(f"Résultats : {payload}\n")
                    else:
                        messagebox.showerror("Erreur", f"La simulation a échoué :\n{payload}")
        except queue.Empty:
            pass
        self.root.after(100, self._poll)


# --------------------------------------------------------------------------- entrée
def selftest():
    """Lance l'exemple fourni sans interface, dans un dossier temporaire. Code retour 0 si OK."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix='easyrothc_')
    app_paths.workspace_dir = lambda: tmp  # isole le test du vrai dossier de l'utilisateur
    app_paths.ensure_workspace()
    cfg = app_paths.load_config()
    cfg.update(excel_file='example.xlsx', excel_sheet='example', output_folder='selftest',
               nbr_year='5', init_mode='spin', init_set_soc=None)
    out = run_simulation(cfg)
    files = os.listdir(out)
    print("Fichiers produits :", files)
    if not any(f.endswith('.xlsx') for f in files):
        print("ECHEC : aucun fichier .xlsx produit")
        return 1
    print("SELFTEST OK")
    return 0


def main():
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    import tkinter as tk
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
