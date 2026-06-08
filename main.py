import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from io import BytesIO

from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Survey Question Bar Chart App",
    page_icon="📊",
    layout="wide"
)





st.markdown(
    """
    ### Developed by Prana Ugiana Gio

    **Website:** [pranaugi.com](https://pranaugi.com/)

    **YouTube:** [STATKOMAT](https://www.youtube.com/@STATKOMAT)

    **Online Store:** [lynk.id/statkomat](https://lynk.id/statkomat)

    **Training Data for This Application:**  
    [Download training data from Google Drive](https://drive.google.com/drive/folders/13TkngBelZNqGcxLGRsvuM-1wzBsmiwY4?usp=sharing)


    ---
    """
)















st.title("📊 Survey Question Bar Chart App")
st.caption(
    "Aplikasi untuk membuat grafik batang frekuensi atau persentase dari beberapa item pertanyaan, "
    "dengan opsi split kategori seperti Jenis Kelamin atau Pendidikan."
)


# =====================================================
# COLOR PALETTES
# =====================================================

COLOR_PALETTES = {
    "Academic Blue": [
        "#1F4E79", "#5B9BD5", "#70AD47", "#FFC000", "#A5A5A5",
        "#ED7D31", "#7030A0", "#C00000", "#00A6A6", "#595959"
    ],
    "Scopus Orange Blue Green": [
        "#E97132", "#4472C4", "#70AD47", "#FFC000", "#7030A0",
        "#A5A5A5", "#C00000", "#00A6A6", "#595959", "#ED7D31"
    ],
    "Nature Green": [
        "#375623", "#548235", "#70AD47", "#A9D18E", "#C5E0B4",
        "#806000", "#BF9000", "#FFC000", "#7F7F7F", "#595959"
    ],
    "Warm Publication": [
        "#C55A11", "#E97132", "#F4B183", "#FFD966", "#A64D79",
        "#7030A0", "#8064A2", "#B4A7D6", "#666666", "#999999"
    ],
    "Black Gray": [
        "#000000", "#404040", "#666666", "#808080", "#A6A6A6",
        "#BFBFBF", "#D9D9D9", "#595959", "#262626", "#8C8C8C"
    ],
    "High Contrast": [
        "#003f5c", "#bc5090", "#ffa600", "#58508d", "#ff6361",
        "#2f4b7c", "#665191", "#a05195", "#d45087", "#f95d6a"
    ]
}


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def read_uploaded_file(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):
        try:
            return pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            return pd.read_csv(uploaded_file, encoding="latin-1")

    if file_name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file, engine="openpyxl")

    if file_name.endswith(".xls"):
        return pd.read_excel(uploaded_file)

    raise ValueError("Format file tidak didukung. Gunakan CSV, XLSX, atau XLS.")


@st.cache_data
def read_default_dataset(path):
    return pd.read_excel(path, engine="openpyxl")


def clean_dataframe(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.dropna(how="all")

    unnamed_cols = [
        col for col in df.columns
        if str(col).lower().startswith("unnamed")
    ]

    for col in unnamed_cols:
        if df[col].isna().all():
            df = df.drop(columns=[col])

    return df


def detect_question_columns(columns):
    question_cols = []

    for col in columns:
        col_str = str(col).strip().lower()

        if col_str.startswith("pertanyaan"):
            question_cols.append(col)

    return question_cols


def safe_sort(values):
    values = list(values)

    numeric_values = pd.to_numeric(pd.Series(values), errors="coerce")
    if numeric_values.notna().all():
        return [
            x[0] for x in sorted(
                zip(values, numeric_values),
                key=lambda item: item[1]
            )
        ]

    return sorted(values, key=lambda x: str(x).lower())


def make_long_data(df, selected_questions, use_category=False, category_col=None):
    id_vars = []

    if use_category and category_col is not None:
        id_vars.append(category_col)

    long_df = df.melt(
        id_vars=id_vars,
        value_vars=selected_questions,
        var_name="Question",
        value_name="Response"
    )

    long_df = long_df.dropna(subset=["Response"])
    long_df["Question"] = long_df["Question"].astype(str)
    long_df["Response"] = long_df["Response"].astype(str).str.strip()

    if use_category and category_col is not None:
        long_df[category_col] = long_df[category_col].astype(str).str.strip()
        long_df = long_df.dropna(subset=[category_col])

    long_df = long_df[long_df["Response"] != ""]

    return long_df


def build_summary_table(
    long_df,
    selected_questions,
    response_order,
    value_mode,
    percentage_basis,
    use_category=False,
    category_col=None
):
    if use_category and category_col is not None:
        working = long_df.copy()
        working["X Label"] = (
            working["Question"].astype(str)
            + " | "
            + working[category_col].astype(str)
        )

        index_order = []
        category_values = safe_sort(working[category_col].dropna().astype(str).unique())

        for q in selected_questions:
            for cat in category_values:
                label = f"{q} | {cat}"
                if label in working["X Label"].values:
                    index_order.append(label)

        freq_table = (
            working
            .groupby(["X Label", "Response"], sort=False)
            .size()
            .unstack(fill_value=0)
        )

        freq_table = freq_table.reindex(index_order)

    else:
        freq_table = (
            long_df
            .groupby(["Question", "Response"], sort=False)
            .size()
            .unstack(fill_value=0)
        )

        freq_table = freq_table.reindex([str(q) for q in selected_questions])

    # Susun urutan response
    existing_responses = list(freq_table.columns)
    ordered_responses = [r for r in response_order if r in existing_responses]
    remaining_responses = [r for r in existing_responses if r not in ordered_responses]
    final_response_order = ordered_responses + remaining_responses

    freq_table = freq_table[final_response_order]

    if value_mode == "Persentase (%)":
        if percentage_basis == "Setiap bar menjadi 100%":
            denominator = freq_table.sum(axis=1).replace(0, np.nan)
            plot_table = freq_table.div(denominator, axis=0) * 100
        else:
            total = freq_table.values.sum()
            plot_table = freq_table / total * 100 if total else freq_table * 0
    else:
        plot_table = freq_table.astype(float)

    return freq_table, plot_table


def format_preview_table(table, value_mode, decimal_digits):
    if value_mode == "Persentase (%)":
        return table.map(lambda x: "" if pd.isna(x) else f"{x:.{decimal_digits}f}%")

    return table.fillna(0).astype(int)


def create_bar_chart(
    plot_table,
    chart_type,
    value_mode,
    category_colors,
    title,
    subtitle,
    x_label,
    y_label,
    legend_title,
    figure_width,
    figure_height,
    bar_width,
    show_grid,
    show_value_labels,
    label_decimal_digits,
    label_min_value,
    x_tick_rotation,
    font_family,
    title_font_size,
    subtitle_font_size,
    axis_font_size,
    tick_font_size,
    legend_font_size,
    label_font_size,
    title_color,
    subtitle_color,
    axis_color,
    tick_color,
    legend_color,
    label_color,
    edge_color,
    edge_width,
    legend_position
):
    plt.rcParams["font.family"] = font_family

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))

    x_labels = plot_table.index.astype(str).tolist()
    x = np.arange(len(x_labels))
    categories = plot_table.columns.tolist()

    if chart_type == "Stacked Bar":
        bottom = np.zeros(len(plot_table))

        for category in categories:
            values = plot_table[category].fillna(0).to_numpy(dtype=float)
            color = category_colors.get(category, "#808080")

            bars = ax.bar(
                x,
                values,
                bottom=bottom,
                width=bar_width,
                label=category,
                color=color,
                edgecolor=edge_color,
                linewidth=edge_width
            )

            if show_value_labels:
                for i, value in enumerate(values):
                    if value <= 0 or value < label_min_value:
                        continue

                    label = (
                        f"{value:.{label_decimal_digits}f}%"
                        if value_mode == "Persentase (%)"
                        else f"{int(round(value))}"
                    )

                    ax.text(
                        x[i],
                        bottom[i] + value / 2,
                        label,
                        ha="center",
                        va="center",
                        fontsize=label_font_size,
                        color=label_color
                    )

            bottom += values

    else:
        n_categories = len(categories)
        total_width = bar_width
        single_width = total_width / max(n_categories, 1)

        for idx, category in enumerate(categories):
            values = plot_table[category].fillna(0).to_numpy(dtype=float)
            color = category_colors.get(category, "#808080")

            offset = (idx - (n_categories - 1) / 2) * single_width

            bars = ax.bar(
                x + offset,
                values,
                width=single_width * 0.92,
                label=category,
                color=color,
                edgecolor=edge_color,
                linewidth=edge_width
            )

            if show_value_labels:
                for bar, value in zip(bars, values):
                    if value <= 0 or value < label_min_value:
                        continue

                    label = (
                        f"{value:.{label_decimal_digits}f}%"
                        if value_mode == "Persentase (%)"
                        else f"{int(round(value))}"
                    )

                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        label,
                        ha="center",
                        va="bottom",
                        fontsize=label_font_size,
                        color=label_color
                    )

    ax.set_title(
        title,
        fontsize=title_font_size,
        fontweight="bold",
        color=title_color,
        pad=18
    )

    if subtitle.strip():
        ax.text(
            0.5,
            1.01,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_font_size,
            color=subtitle_color
        )

    ax.set_xlabel(x_label, fontsize=axis_font_size, color=axis_color, labelpad=10)
    ax.set_ylabel(y_label, fontsize=axis_font_size, color=axis_color, labelpad=10)

    ax.set_xticks(x)
    ax.set_xticklabels(
        x_labels,
        rotation=x_tick_rotation,
        ha="right" if x_tick_rotation > 0 else "center",
        fontsize=tick_font_size,
        color=tick_color
    )

    ax.tick_params(axis="y", labelsize=tick_font_size, colors=tick_color)

    if value_mode == "Persentase (%)":
        ax.set_ylim(0, 100 if chart_type == "Stacked Bar" else None)

    if show_grid:
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
        ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if legend_position == "Di luar kanan":
        legend = ax.legend(
            title=legend_title,
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            frameon=True,
            fontsize=legend_font_size,
            title_fontsize=legend_font_size
        )
    elif legend_position == "Bawah":
        legend = ax.legend(
            title=legend_title,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=min(4, max(1, len(categories))),
            frameon=True,
            fontsize=legend_font_size,
            title_fontsize=legend_font_size
        )
    else:
        legend = ax.legend(
            title=legend_title,
            loc="upper right",
            frameon=True,
            fontsize=legend_font_size,
            title_fontsize=legend_font_size
        )

    for text in legend.get_texts():
        text.set_color(legend_color)

    legend.get_title().set_color(legend_color)

    fig.tight_layout()
    return fig


def fig_to_png_bytes(fig, dpi, transparent_background=False):
    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="none" if transparent_background else "white",
        transparent=transparent_background
    )

    buffer.seek(0)
    return buffer


def dataframe_to_excel_bytes(long_df, freq_table, plot_table):
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        long_df.to_excel(writer, sheet_name="Long Data", index=False)
        freq_table.to_excel(writer, sheet_name="Frequency Table")
        plot_table.to_excel(writer, sheet_name="Chart Table")

        workbook = writer.book

        header_fill = PatternFill(
            start_color="D9EAF7",
            end_color="D9EAF7",
            fill_type="solid"
        )

        thin_border = Border(
            left=Side(style="thin", color="DDDDDD"),
            right=Side(style="thin", color="DDDDDD"),
            top=Side(style="thin", color="DDDDDD"),
            bottom=Side(style="thin", color="DDDDDD")
        )

        for sheet_name in workbook.sheetnames:
            ws = workbook[sheet_name]
            ws.freeze_panes = "A2"

            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = header_fill
                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center",
                    wrap_text=True
                )
                cell.border = thin_border

            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    cell.border = thin_border

            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                max_length = 0

                for cell in ws[col_letter]:
                    if cell.value is not None:
                        max_length = max(max_length, len(str(cell.value)))

                ws.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 40)

    output.seek(0)
    return output.getvalue()


# =====================================================
# LOAD DATA
# =====================================================

st.sidebar.header("1. Upload Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload file Excel atau CSV",
    type=["xlsx", "xls", "csv"]
)

use_default_data = st.sidebar.checkbox(
    "Gunakan dataset.xlsx jika tersedia",
    value=True
)

DATA_PATH = Path("dataset.xlsx")

try:
    if uploaded_file is not None:
        df = read_uploaded_file(uploaded_file)
    elif use_default_data and DATA_PATH.exists():
        df = read_default_dataset(DATA_PATH)
    else:
        st.info("Silakan upload dataset Excel/CSV terlebih dahulu.")
        st.stop()

except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

df = clean_dataframe(df)

if df.empty:
    st.error("Dataset kosong.")
    st.stop()

columns = df.columns.tolist()
question_candidates = detect_question_columns(columns)

if not question_candidates:
    question_candidates = columns


# =====================================================
# SIDEBAR SETTINGS
# =====================================================

st.sidebar.header("2. Pilih Pertanyaan")

selected_questions = st.sidebar.multiselect(
    "Pilih item pertanyaan yang ingin ditampilkan",
    columns,
    default=question_candidates[:4]
)

if not selected_questions:
    st.warning("Pilih minimal satu item pertanyaan.")
    st.stop()


st.sidebar.header("3. Variabel Kategori")

use_category = st.sidebar.checkbox(
    "Gunakan variabel kategori",
    value=False
)

non_question_columns = [
    col for col in columns
    if col not in selected_questions
]

category_col = None

if use_category:
    default_category_index = 0

    preferred_categories = ["Jenis Kelamin", "Pendidikan"]

    for preferred in preferred_categories:
        if preferred in non_question_columns:
            default_category_index = non_question_columns.index(preferred)
            break

    category_col = st.sidebar.selectbox(
        "Pilih variabel kategori",
        non_question_columns,
        index=default_category_index
    )


st.sidebar.header("4. Jenis Grafik")

value_mode = st.sidebar.radio(
    "Tampilkan nilai sebagai",
    ["Frekuensi", "Persentase (%)"],
    horizontal=True
)

percentage_basis = st.sidebar.selectbox(
    "Basis persentase",
    [
        "Setiap bar menjadi 100%",
        "Dari total seluruh data"
    ],
    index=0,
    disabled=value_mode == "Frekuensi"
)

chart_type = st.sidebar.radio(
    "Tipe grafik batang",
    ["Stacked Bar", "Grouped Bar"],
    horizontal=True
)


# =====================================================
# LONG DATA AND TABLES
# =====================================================

long_df = make_long_data(
    df=df,
    selected_questions=selected_questions,
    use_category=use_category,
    category_col=category_col
)

if long_df.empty:
    st.error("Tidak ada data valid setelah diproses.")
    st.stop()

response_values = long_df["Response"].dropna().astype(str).unique().tolist()
response_values = safe_sort(response_values)

st.sidebar.header("5. Urutan Jawaban")

response_order = st.sidebar.multiselect(
    "Urutan kategori jawaban",
    response_values,
    default=response_values
)

if not response_order:
    response_order = response_values

freq_table, plot_table = build_summary_table(
    long_df=long_df,
    selected_questions=selected_questions,
    response_order=response_order,
    value_mode=value_mode,
    percentage_basis=percentage_basis,
    use_category=use_category,
    category_col=category_col
)


# =====================================================
# SIDEBAR COLOR SETTINGS
# =====================================================

st.sidebar.header("6. Warna Grafik")

palette_name = st.sidebar.selectbox(
    "Pilih palet warna",
    list(COLOR_PALETTES.keys()),
    index=0
)

palette = COLOR_PALETTES[palette_name]

category_colors = {}

for i, response in enumerate(plot_table.columns):
    default_color = palette[i % len(palette)]

    category_colors[response] = st.sidebar.color_picker(
        f"Warna: {response}",
        default_color
    )


# =====================================================
# SIDEBAR TEXT AND STYLE
# =====================================================

st.sidebar.header("7. Pengaturan Teks")

font_family = st.sidebar.selectbox(
    "Jenis font",
    ["Arial", "Times New Roman", "DejaVu Sans", "DejaVu Serif"],
    index=0
)

title = st.sidebar.text_area(
    "Judul grafik",
    value="Distribution of Survey Responses",
    height=70
)

subtitle = st.sidebar.text_input(
    "Subjudul",
    value="Based on selected question items"
)

x_label = st.sidebar.text_input(
    "Label sumbu X",
    value="Question" if not use_category else "Question | Category"
)

y_label = st.sidebar.text_input(
    "Label sumbu Y",
    value="Frequency" if value_mode == "Frekuensi" else "Percentage (%)"
)

legend_title = st.sidebar.text_input(
    "Judul legenda",
    value="Response"
)

title_font_size = st.sidebar.slider("Ukuran font judul", 10, 40, 18)
subtitle_font_size = st.sidebar.slider("Ukuran font subjudul", 8, 30, 12)
axis_font_size = st.sidebar.slider("Ukuran font label sumbu", 8, 28, 12)
tick_font_size = st.sidebar.slider("Ukuran font tick", 6, 24, 10)
legend_font_size = st.sidebar.slider("Ukuran font legenda", 6, 24, 10)
label_font_size = st.sidebar.slider("Ukuran font label nilai", 6, 24, 9)

title_color = st.sidebar.color_picker("Warna judul", "#000000")
subtitle_color = st.sidebar.color_picker("Warna subjudul", "#595959")
axis_color = st.sidebar.color_picker("Warna label sumbu", "#000000")
tick_color = st.sidebar.color_picker("Warna tick", "#000000")
legend_color = st.sidebar.color_picker("Warna legenda", "#000000")
label_color = st.sidebar.color_picker("Warna label nilai", "#000000")


st.sidebar.header("8. Pengaturan Grafik")

figure_width = st.sidebar.slider("Lebar grafik", 6.0, 24.0, 12.0, 0.5)
figure_height = st.sidebar.slider("Tinggi grafik", 4.0, 18.0, 7.0, 0.5)

bar_width = st.sidebar.slider("Lebar batang", 0.2, 1.0, 0.72, 0.02)

x_tick_rotation = st.sidebar.slider(
    "Rotasi teks sumbu X",
    0,
    90,
    25,
    step=5
)

show_grid = st.sidebar.checkbox("Tampilkan grid horizontal", value=True)

show_value_labels = st.sidebar.checkbox(
    "Tampilkan label nilai pada batang",
    value=True
)

label_decimal_digits = st.sidebar.slider(
    "Jumlah digit angka di belakang koma",
    0,
    4,
    1
)

label_min_value = st.sidebar.number_input(
    "Minimal nilai yang diberi label",
    min_value=0.0,
    value=1.0,
    step=1.0
)

edge_color = st.sidebar.color_picker(
    "Warna garis tepi batang",
    "#FFFFFF"
)

edge_width = st.sidebar.slider(
    "Ketebalan garis tepi batang",
    0.0,
    3.0,
    0.6,
    0.1
)

legend_position = st.sidebar.selectbox(
    "Posisi legenda",
    ["Di luar kanan", "Di dalam kanan atas", "Bawah"],
    index=0
)

st.sidebar.header("9. Download PNG")

dpi = st.sidebar.selectbox(
    "Resolusi PNG / DPI",
    [300, 600, 900, 1200, 1500],
    index=1
)

transparent_background = st.sidebar.checkbox(
    "Background PNG transparan",
    value=False
)


# =====================================================
# MAIN DISPLAY
# =====================================================

st.subheader("Preview Dataset")
st.dataframe(df.head(100), use_container_width=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Responden / Baris", len(df))

with col2:
    st.metric("Jumlah Pertanyaan Dipilih", len(selected_questions))

with col3:
    st.metric("Jumlah Kategori Jawaban", len(plot_table.columns))


st.subheader("Data Format Long")
st.dataframe(long_df.head(100), use_container_width=True)

st.subheader("Tabel Frekuensi")
st.dataframe(freq_table.astype(int), use_container_width=True)

st.subheader("Tabel untuk Grafik")
st.dataframe(
    format_preview_table(
        plot_table,
        value_mode=value_mode,
        decimal_digits=label_decimal_digits
    ),
    use_container_width=True
)


# =====================================================
# CREATE CHART
# =====================================================

fig = create_bar_chart(
    plot_table=plot_table,
    chart_type=chart_type,
    value_mode=value_mode,
    category_colors=category_colors,
    title=title,
    subtitle=subtitle,
    x_label=x_label,
    y_label=y_label,
    legend_title=legend_title,
    figure_width=figure_width,
    figure_height=figure_height,
    bar_width=bar_width,
    show_grid=show_grid,
    show_value_labels=show_value_labels,
    label_decimal_digits=label_decimal_digits,
    label_min_value=label_min_value,
    x_tick_rotation=x_tick_rotation,
    font_family=font_family,
    title_font_size=title_font_size,
    subtitle_font_size=subtitle_font_size,
    axis_font_size=axis_font_size,
    tick_font_size=tick_font_size,
    legend_font_size=legend_font_size,
    label_font_size=label_font_size,
    title_color=title_color,
    subtitle_color=subtitle_color,
    axis_color=axis_color,
    tick_color=tick_color,
    legend_color=legend_color,
    label_color=label_color,
    edge_color=edge_color,
    edge_width=edge_width,
    legend_position=legend_position
)

st.subheader("Grafik Batang")
st.pyplot(fig, use_container_width=False)


# =====================================================
# DOWNLOAD BUTTONS
# =====================================================

png_buffer = fig_to_png_bytes(
    fig=fig,
    dpi=dpi,
    transparent_background=transparent_background
)

st.download_button(
    label=f"⬇️ Download Grafik PNG ({dpi} DPI)",
    data=png_buffer,
    file_name="survey_bar_chart.png",
    mime="image/png"
)

plt.close(fig)

excel_bytes = dataframe_to_excel_bytes(
    long_df=long_df,
    freq_table=freq_table,
    plot_table=plot_table
)

st.download_button(
    label="⬇️ Download Tabel Rekap ke Excel",
    data=excel_bytes,
    file_name="survey_bar_chart_summary.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)