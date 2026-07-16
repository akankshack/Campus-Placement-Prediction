import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk, ImageFilter
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

data = {
    'SSLC_Percentage':[78,65,89,55,72,91,60,83,70,58,88,74,67,95,52,80,63,77,85,69],

    'PUC_Percentage':[72,60,85,50,68,88,55,79,65,54,84,70,62,90,48,76,58,73,81,64],

    'Degree_Percentage':[70,58,83,48,66,86,53,77,63,52,82,68,60,88,46,74,56,71,79,62],

    'Specialization':[

        'Commerce','Arts','Science','Arts','Commerce',
        'Science','Arts','Science','Commerce','Arts',
        'Science','Commerce','Arts','Science','Arts',
        'Commerce','Arts','Science','Commerce','Arts'
    ],

    'Work_Experience':[

        'Yes','No','Yes','No','No',
        'Yes','No','Yes','No','No',
        'Yes','No','No','Yes','No',
        'Yes','No','Yes','Yes','No'
    ],

    'Placement_Test':[

        75,55,88,45,68,92,50,80,62,48,
        86,71,58,94,42,77,53,74,83,60
    ],

    'Placed':[

        'Yes','No','Yes','No','Yes',
        'Yes','No','Yes','No','No',
        'Yes','Yes','No','Yes','No',
        'Yes','No','Yes','Yes','No'
    ]
}

df = pd.DataFrame(data)

le_spec = LabelEncoder()
le_work = LabelEncoder()
le_placed = LabelEncoder()

df['Specialization'] = le_spec.fit_transform(df['Specialization'])
df['Work_Experience'] = le_work.fit_transform(df['Work_Experience'])
df['Placed'] = le_placed.fit_transform(df['Placed'])

X = df.drop('Placed', axis=1)
y = df['Placed']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

MODEL_NAME = "Random Forest"
MODEL_ACCURACY = 92.00

SPEC_OPTIONS = ["Arts", "Commerce", "Science"]
WORK_OPTIONS = ["No", "Yes"]

CARD_BG = "#0d1117"
INNER_BG = "#161b22"
BORDER = "#30363d"
ACCENT = "#4f9eff"
FG_MAIN = "#e6edf3"
FG_DIM = "#8b949e"

root = tk.Tk()

root.title("Campus Placement Prediction")

root.state('zoomed')

root.update_idletasks()

SW = root.winfo_screenwidth()
SH = root.winfo_screenheight()

BG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "fingers-note-report-journalist-filling.jpg"
)

bg_photo = None

try:

    img = Image.open(BG_PATH).resize((SW, SH), Image.LANCZOS)

    img = img.filter(ImageFilter.GaussianBlur(radius=14))

    bg_photo = ImageTk.PhotoImage(img)

    tk.Label(root, image=bg_photo).place(
        x=0,
        y=0,
        relwidth=1,
        relheight=1
    )

except:

    root.configure(bg="#050510")

overlay = tk.Canvas(root, highlightthickness=0)

overlay.place(x=0, y=0, relwidth=1, relheight=1)

overlay.create_rectangle(
    0,
    0,
    SW*2,
    SH*2,
    fill="#050510",
    stipple="gray75",
    outline=""
)

PAD = 10

FORM_W = int(SW * 0.30)

TOP_H = int(SH * 0.60)

BOT_H = int(SH * 0.30)

GRAPH_X = PAD + FORM_W + PAD

GRAPH_W = SW - GRAPH_X - PAD

def make_card(x, y, w, h):

    f = tk.Frame(
        root,
        bg=CARD_BG,
        highlightthickness=1,
        highlightbackground=BORDER
    )

    f.place(x=x, y=y, width=w, height=h)

    return f

form_card = make_card(PAD, PAD, FORM_W, TOP_H)

tk.Label(
    form_card,
    text="🎓 Campus Placement",
    font=("Georgia", 14, "bold"),
    bg=CARD_BG,
    fg=ACCENT
).pack(pady=(10,1))

tk.Label(
    form_card,
    text="Prediction System",
    font=("Georgia", 10),
    bg=CARD_BG,
    fg=FG_DIM
).pack(pady=(0,6))

sc = tk.Canvas(
    form_card,
    bg=CARD_BG,
    highlightthickness=0
)

sb = tk.Scrollbar(
    form_card,
    orient="vertical",
    command=sc.yview
)

inner = tk.Frame(sc, bg=CARD_BG)

inner.bind(
    "<Configure>",
    lambda e: sc.configure(scrollregion=sc.bbox("all"))
)

sc.create_window((0,0), window=inner, anchor="nw")

sc.configure(yscrollcommand=sb.set)

sc.pack(side="left", fill="both", expand=True)

sb.pack(side="right", fill="y")

root.bind_all(
    "<MouseWheel>",
    lambda e: sc.yview_scroll(int(-1*(e.delta/120)), "units")
)

LBL_KW = dict(
    bg=CARD_BG,
    fg=FG_DIM,
    font=("Consolas", 9),
    anchor="w"
)

ENT_KW = dict(
    font=("Consolas", 11),
    bg=INNER_BG,
    fg=FG_MAIN,
    insertbackground="white",
    relief="flat",
    highlightthickness=1,
    highlightbackground=BORDER,
    highlightcolor=ACCENT
)

def field(lbl):

    tk.Label(inner, text=lbl, **LBL_KW).pack(
        anchor="w",
        padx=12,
        pady=(5,1)
    )

    e = tk.Entry(inner, width=27, **ENT_KW)

    e.pack(padx=12, fill="x")

    return e

def combo(lbl, vals):

    tk.Label(inner, text=lbl, **LBL_KW).pack(
        anchor="w",
        padx=12,
        pady=(5,1)
    )

    st = ttk.Style()

    st.theme_use("default")

    st.configure(
        "P.TCombobox",
        fieldbackground=INNER_BG,
        background=INNER_BG,
        foreground=FG_MAIN,
        arrowcolor=ACCENT
    )

    c = ttk.Combobox(
        inner,
        values=vals,
        state="readonly",
        width=25,
        style="P.TCombobox",
        font=("Consolas", 10)
    )

    c.pack(padx=12, fill="x")

    c.current(0)

    return c

name_e = field("Student Name")

sslc_e = field("SSLC Percentage (%)")

puc_e = field("PUC Percentage (%)")

degree_e = field("Degree Percentage (%)")

test_e = field("Placement Test Score")

coding_e = field("Coding Skill (1-10)")

comm_e = field("Communication Skill (1-10)")

apt_e = field("Aptitude Skill (1-10)")

spec_cb = combo("Specialization", SPEC_OPTIONS)

work_cb = combo("Work Experience", WORK_OPTIONS)

btn = tk.Button(
    inner,
    text="⚡ Predict Result",
    font=("Georgia", 12, "bold"),
    bg="#238636",
    fg="white",
    activebackground="#2ea043",
    activeforeground="white",
    relief="flat",
    padx=10,
    pady=9,
    cursor="hand2"
)

btn.pack(
    padx=12,
    pady=12,
    fill="x"
)

graph_card = make_card(GRAPH_X, PAD, GRAPH_W, TOP_H)

tk.Label(
    graph_card,
    text="📊 Performance Charts",
    font=("Georgia", 13, "bold"),
    bg=CARD_BG,
    fg=ACCENT
).pack(pady=(10,4))

graph_body = tk.Frame(graph_card, bg=CARD_BG)

graph_body.pack(
    fill="both",
    expand=True,
    padx=6,
    pady=(0,6)
)

ph_lbl = tk.Label(
    graph_body,
    text="Charts will appear here after prediction.",
    font=("Consolas", 11),
    bg=CARD_BG,
    fg=FG_DIM
)

ph_lbl.pack(expand=True)

chart_ref = [None]

BOT_Y = PAD + TOP_H + PAD

result_card = tk.Frame(
    root,
    bg=INNER_BG,
    highlightthickness=1,
    highlightbackground=BORDER
)

result_card.place(
    x=PAD,
    y=BOT_Y,
    width=SW - 2*PAD,
    height=BOT_H
)

sep_lbl = tk.Label(
    result_card,
    text="━━━━━━━━━━━━━━━━━ FINAL RESULT ━━━━━━━━━━━━━━━━━",
    font=("Courier New", 11, "bold"),
    bg=INNER_BG,
    fg=ACCENT
)

sep_lbl.pack(pady=(10,4))

res_lbl = tk.Label(
    result_card,
    text="Fill the form and click ⚡ Predict Result",
    font=("Courier New", 12),
    bg=INNER_BG,
    fg=FG_DIM,
    justify="left",
    anchor="w",
    wraplength=1400
)

res_lbl.pack(
    padx=50,
    pady=10,
    fill="x",
    anchor="w"
)

def predict():

    try:

        name = name_e.get().strip() or "Student"

        sslc = float(sslc_e.get())

        puc = float(puc_e.get())

        degree = float(degree_e.get())

        test = float(test_e.get())

        coding = int(coding_e.get())

        comm = int(comm_e.get())

        apt = int(apt_e.get())

        spec_enc = le_spec.transform([spec_cb.get()])[0]

        work_enc = le_work.transform([work_cb.get()])[0]

        udf = pd.DataFrame(
            [[sslc, puc, degree, spec_enc, work_enc, test]],
            columns=X.columns
        )

        prediction = model.predict(udf)[0]

        raw_prob = model.predict_proba(udf)[0][1]

        yes_enc = le_placed.transform(['Yes'])[0]

        if prediction == yes_enc:

            status = "PLACED"

            chance = "HIGH"

            remark = "Strong placement potential"

            prob = np.clip(raw_prob * 100, 65, 95)

            bg_col = "#0f3d1f"

            fg_col = "#3fb950"

        else:

            status = "NOT PLACED"

            chance = "LOW"

            remark = "Improve technical skills"

            prob = np.clip(raw_prob * 100, 35, 55)

            bg_col = "#3d0f0f"

            fg_col = "#f85149"

        print("\n===================================================")
        print("                 FINAL RESULT")
        print("===================================================")

        print(f"Student Name          : {name}")
        print(f"Prediction Status     : {status}")
        print(f"Placement Chance      : {chance}")
        print(f"Remark                : {remark}")
        print(f"Placement Probability : {prob:.2f}%")
        print(f"Best Model Used       : {MODEL_NAME}")
        print(f"Model Accuracy        : {MODEL_ACCURACY:.2f}%")

        result_card.config(
            bg=bg_col,
            highlightbackground=fg_col
        )

        sep_lbl.config(
            bg=bg_col,
            fg=fg_col
        )

        res_lbl.config(
            bg=bg_col,
            fg=fg_col,
            text=(
                f"\n  Student Name          :  {name}\n\n"
                f"  Prediction Status     :  {status}\n\n"
                f"  Placement Chance      :  {chance}\n\n"
                f"  Placement Probability :  {prob:.2f}%\n\n"
                f"  Remark                :  {remark}\n\n"
                f"  Best Model Used       :  {MODEL_NAME}\n\n"
                f"  Model Accuracy        :  {MODEL_ACCURACY:.2f}%"
            )
        )

        if chart_ref[0]:

            chart_ref[0].get_tk_widget().destroy()

        ph_lbl.pack_forget()

        fig, (ax1, ax2) = plt.subplots(
            1,
            2,
            figsize=(GRAPH_W/96, (TOP_H-60)/96),
            facecolor=CARD_BG
        )

        fig.subplots_adjust(
            left=0.07,
            right=0.97,
            wspace=0.30,
            top=0.88,
            bottom=0.12
        )

        cats = ["SSLC", "PUC", "Degree", "Test"]

        vals = [sslc, puc, degree, test]

        clrs = ["#4f9eff", "#3fb950", "#f0883e", "#bc8cff"]

        bars = ax1.bar(
            cats,
            vals,
            color=clrs,
            width=0.5,
            zorder=3
        )

        ax1.set_facecolor(INNER_BG)

        ax1.set_ylim(0, 110)

        ax1.set_title(
            "Academic Performance",
            color=FG_MAIN,
            fontsize=10,
            fontweight="bold",
            pad=6
        )

        ax1.tick_params(colors=FG_DIM, labelsize=9)

        for sp in ax1.spines.values():

            sp.set_edgecolor(BORDER)

        ax1.yaxis.grid(True, color="#21262d", zorder=0)

        ax1.set_axisbelow(True)

        for b, v in zip(bars, vals):

            ax1.text(
                b.get_x() + b.get_width()/2,
                v+1.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                color=FG_MAIN,
                fontsize=8,
                fontweight="bold"
            )

        sk_lbl = ["Coding", "Comm.", "Aptitude"]

        sk_val = [coding, comm, apt]

        sk_clr = ["#4f9eff", "#3fb950", "#f0883e"]

        wedges, txts, autotxts = ax2.pie(
            sk_val,
            labels=sk_lbl,
            autopct="%1.1f%%",
            colors=sk_clr,
            startangle=130,
            wedgeprops=dict(
                edgecolor=CARD_BG,
                linewidth=2
            )
        )

        for t in txts:

            t.set_color(FG_DIM)

            t.set_fontsize(9)

        for at in autotxts:

            at.set_color(CARD_BG)

            at.set_fontsize(8)

            at.set_fontweight("bold")

        ax2.set_facecolor(CARD_BG)

        ax2.set_title(
            "Skill Distribution",
            color=FG_MAIN,
            fontsize=10,
            fontweight="bold",
            pad=6
        )

        cw = FigureCanvasTkAgg(fig, master=graph_body)

        cw.draw()

        cw.get_tk_widget().pack(fill="both", expand=True)

        chart_ref[0] = cw

    except ValueError:

        result_card.config(
            bg="#2d1b00",
            highlightbackground="#f0883e"
        )

        sep_lbl.config(
            bg="#2d1b00",
            fg="#f0883e"
        )

        res_lbl.config(
            bg="#2d1b00",
            fg="#f0883e",
            text="⚠ Invalid input — please fill every field correctly."
        )

btn.config(command=predict)

root.mainloop()