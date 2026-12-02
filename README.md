# Easy_Roth_Carbon

Python version of The Rothamsted carbon model (RothC) 26.3.  
RothC is a model for the turnover of organic carbon in non-waterlogged topsoil that accounts for the effects of soil type, temperature, soil moisture, and plant cover on the turnover process.

Two model versions are available:
- **RothC_26.3**: the original Coleman & Jenkinson model.
- **RothC_10_N**: the modified version for semi-arid / Mediterranean regions (Farina et al., 2013).

---

## 0. Download & install (no Python needed)

Ready-to-use applications are built automatically for macOS and Windows.

- **Stable versions**: [Releases page](https://github.com/Andros78/Easy_Roth_Carbon/releases)
- **Latest build** (from `main`): [Actions tab](https://github.com/Andros78/Easy_Roth_Carbon/actions/workflows/build.yml) → open the latest green run → *Artifacts* at the bottom of the page (requires a GitHub account, kept 30 days)

| Computer | File |
|---|---|
| Mac with Apple Silicon (M1, M2, M3…) | `EasyRothC-mac-arm64.zip` |
| Mac with Intel processor | `EasyRothC-mac-intel.zip` |
| Windows 10 / 11 | `EasyRothC-windows.zip` |

> Not sure which Mac you have? Apple menu  → *About This Mac*: **Chip** = Apple Silicon, **Processor** = Intel.

### macOS

1. Unzip the file and drag **EasyRothC.app** into your **Applications** folder.
2. **First launch only**: the app is not signed by Apple, so macOS blocks it
   (*"Apple could not verify…"* or *"unidentified developer"*).
   - Double-click the app once and close the warning.
   - Open **System Settings → Privacy & Security**, scroll down and click **Open Anyway** next to EasyRothC.
   - Confirm. Later launches work normally.

   Alternative, in the Terminal:
   ```bash
   xattr -dr com.apple.quarantine /Applications/EasyRothC.app
   ```
3. The first launch can take 10–20 seconds.

### Windows

1. Unzip the file (right-click → *Extract All*). Keep the whole `EasyRothC` folder together.
2. Run `EasyRothC\EasyRothC.exe`.
3. If *"Windows protected your PC"* (SmartScreen) appears: click **More info → Run anyway**.

### Where are my files?

On first launch the application creates a working folder in your **Documents**:

```
Documents/EasyRothC/
├── config/config.txt   parameters (including advanced hyper-parameters)
├── input_data/         input Excel files (example.xlsx is provided)
└── output_data/        simulation results, one folder per run
```

### Using the application

The interface is in French.

1. **Fichier Excel**: click **Parcourir…** (Browse) and choose your input file (see section 1). The **Feuille** (sheet) list fills automatically.
2. Set the results folder name (*Nom du dossier de résultats*), number of years (*Nombre d'années*), model version (*Version du modèle*), initialization mode (*Initialisation*) and soil water options (see section 2).
3. Click **Lancer la simulation** (Run). The log shows progress; at the end click **Ouvrir les résultats** (Open results).
4. **Paramètres avancés** (Advanced parameters) opens `config.txt` to edit the hyper-parameters (`rmf_min`, `decomp_params`, …). Save the file; changes are used at the next run. **Dossier de travail** opens the working folder.

If a results folder already exists, a new one with a date/time suffix is created; nothing is overwritten.

---

## 1. Input Excel File

The input file should contain the following columns:

- **Year**: Year of the data
- **Month**: Month of the data
- **Temp**: Monthly average temperature (°C)
- **Rain**: Monthly rainfall (mm)
- **ETP**: Monthly evapotranspiration (mm)
- **C_inp**: Carbon input monthly (tC/ha)
- **FYM**: Carbon from farmyard manure (tC/ha)
- **PC**: Plant cover (1 if present, 0 otherwise)
- **DPM_RPM**: Ratio of decomposable to resistant plant material (dpm/rpm) (see Coleman)
- **Clay**: Percentage of clay in the soil (0 to 100)
- **Depth**: Soil depth (cm)
- **SOC**: Soil Organic Carbon at the start of the simulation (tC/ha over the first `Depth` cm)

Optional columns (used by `RothC_10_N`): **Silt** (%) and **Bulk_density** (g/cm³).

Soil properties (Clay, Depth, SOC, DPM_RPM, Silt, Bulk_density) are read from the first row. Missing values fall back to defaults (Clay 27, Depth 30, SOC 37, DPM_RPM 1.44, Silt 10, Bulk_density 1.3) and are reported in `journal.txt`.

The climate data is looped if the simulation is longer than the data.

---

## 2. Configuration File

Parameters are stored in `config/config.txt` (a Python dictionary). The application edits it for you; when running from source you can edit it by hand.

- **excel_file** / **excel_sheet**: input file (in `input_data/`) and sheet name
- **output_folder**: name of the results folder (in `output_data/`)
- **nbr_year**: Number of years to simulate
- **mode**: `RothC_26.3` or `RothC_10_N` (application only; `main.py` uses `RothC_26.3`)
- **init_mode**: Initialization mode (`spin`, `set`, or `weihermuller`)
  - **Weihermuller mode** (see Weihermuller et al., 2013):
    - `self.rpm = (0.1847 * self.soc + 0.1555) * (self.clay + 1.2750)**(-0.1158)`
    - `self.hum = (0.7148 * self.soc + 0.5069) * (self.clay + 0.3421)**0.0184`
    - `self.bio = (0.0140 * self.soc + 0.0075) * (self.clay + 8.8473)**0.0567`
    - `self.iom = 0.049 * self.soc**1.139`
    - `self.dpm = self.soc - (self.rpm + self.hum + self.bio + self.iom)`
  - **Spin mode**: Finds equilibrium in soil dynamics by iterating over carbon inputs. If no equilibrium is found, a warning is written in `journal.txt`.
  - **Set mode**: Allows manual initialization of carbon pools (`init_set_soc`): `[dpm, rpm, hum, bio, iom]`

- **swc**: Initial soil moisture deficit in mm (≤ 0; 0 = field capacity, default: 0)
- **swc_reset_month**: Month (1–12) at which the soil is assumed back to field capacity (default: 1 = January). `None` disables it and lets the deficit evolve continuously (original RothC 26.3 behaviour).
- **SHOW**: Set to 1 to display graphics, 0 otherwise (`main.py` only)

### Hyper-parameters

- **rmf_min**: Minimum rate modifying factor for moisture (default: 0.2)
- **decomp_params**: Decomposition rate constants DPM, RPM, BIO, HUM (default: `[10, 0.3, 0.66, 0.02]`)
- **decomp_ratio**: Decomposition ratio BIO / HUM (default: `[0.46, 0.54]`)
- **fym_ratio**: Farmyard manure ratio DPM / RPM / HUM (default: `[0.49, 0.49, 0.02]`)

---

## 3. Running the Model from source

Requires Python 3.11+.

```bash
pip install -r requirements.txt

python gui.py    # graphical interface (uses config/, input_data/, output_data/ of the project)
python main.py   # command line, reads config/config.txt
```

Regression tests:

```bash
pip install pytest
python -m pytest tests
```

Outputs (in the results folder): yearly and monthly results (`.xlsx`), carbon pool and CO₂ emission charts (`.png`), and `journal.txt` (initial pools, parameters, warnings).

---

## 4. Building the executables (maintainers)

The applications are built by GitHub Actions ([.github/workflows/build.yml](.github/workflows/build.yml)) on every push to `main`: macOS Apple Silicon, macOS Intel and Windows. Each build runs a self-test (`EasyRothC --selftest`) on the example file.

To publish a version on the Releases page, push a tag:

```bash
git tag v1.0.0
git push --tags
```

To build locally (a Mac is required for the macOS app; PyInstaller cannot cross-compile):

```bash
pip install -r requirements.txt pyinstaller
pyinstaller EasyRothC.spec --noconfirm
# macOS   -> dist/EasyRothC.app
# Windows -> dist/EasyRothC/EasyRothC.exe
```

---

## 5. Example

![Alt text](output_data/example/carbon_stocks_per_pool.png)
![Alt text](output_data/example/emisiones_C_mensuales.png)

tags:
roth carbon
rothC
RothC
Rothamsted Carbon Model 
soil carbon model
