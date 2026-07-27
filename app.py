import gradio as gr
import pandas as pd
import joblib

# Load model and columns
model = joblib.load("mushroom_model.pkl")
columns = joblib.load("mushroom_columns.pkl")


def predict_mushroom(
    cap_shape,
    cap_surface,
    cap_color,
    bruises,
    odor,
    gill_attachment,
    gill_spacing,
    gill_size,
    gill_color,
    stalk_shape,
    stalk_root,
    stalk_surface_above_ring,
    stalk_surface_below_ring,
    stalk_color_above_ring,
    stalk_color_below_ring,
    veil_color,
    ring_number,
    ring_type,
    spore_print_color,
    population,
    habitat,
):

    data = {
        "cap-shape": cap_shape,
        "cap-surface": cap_surface,
        "cap-color": cap_color,
        "bruises": bruises,
        "odor": odor,
        "gill-attachment": gill_attachment,
        "gill-spacing": gill_spacing,
        "gill-size": gill_size,
        "gill-color": gill_color,
        "stalk-shape": stalk_shape,
        "stalk-root": stalk_root,
        "stalk-surface-above-ring": stalk_surface_above_ring,
        "stalk-surface-below-ring": stalk_surface_below_ring,
        "stalk-color-above-ring": stalk_color_above_ring,
        "stalk-color-below-ring": stalk_color_below_ring,
        "veil-color": veil_color,
        "ring-number": ring_number,
        "ring-type": ring_type,
        "spore-print-color": spore_print_color,
        "population": population,
        "habitat": habitat,
    }

    df = pd.DataFrame([data])

    df = pd.get_dummies(df)

    df = df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(df)[0]
    confidence = model.predict_proba(df)[0].max() * 100

    if prediction == "e":
        return f"## 🟢 Edible\n\nConfidence: **{confidence:.2f}%**"
    else:
        return f"## 🔴 Poisonous\n\nConfidence: **{confidence:.2f}%**"


with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# 🍄 Mushroom Classification")
    gr.Markdown(
        "Predict whether a mushroom is **Edible** or **Poisonous** using a Random Forest model."
    )

    with gr.Row():

        with gr.Column():

            cap_shape = gr.Dropdown(["c","f","k","s","x"], label="Cap Shape")
            cap_surface = gr.Dropdown(["g","s","y"], label="Cap Surface")
            cap_color = gr.Dropdown(["c","e","g","n","p","r","u","w","y"], label="Cap Color")
            bruises = gr.Dropdown(["t"], label="Bruises")
            odor = gr.Dropdown(["c","f","l","m","n","p","s","y"], label="Odor")
            gill_attachment = gr.Dropdown(["f"], label="Gill Attachment")
            gill_spacing = gr.Dropdown(["w"], label="Gill Spacing")
            gill_size = gr.Dropdown(["n"], label="Gill Size")
            gill_color = gr.Dropdown(["e","g","h","k","n","o","p","r","u","w","y"], label="Gill Color")
            stalk_shape = gr.Dropdown(["t"], label="Stalk Shape")
            stalk_root = gr.Dropdown(["b","c","e","r"], label="Stalk Root")

        with gr.Column():

            stalk_surface_above_ring = gr.Dropdown(["k","s","y"], label="Stalk Surface Above Ring")
            stalk_surface_below_ring = gr.Dropdown(["k","s","y"], label="Stalk Surface Below Ring")
            stalk_color_above_ring = gr.Dropdown(["c","e","g","n","o","p","w","y"], label="Stalk Color Above Ring")
            stalk_color_below_ring = gr.Dropdown(["c","e","g","n","o","p","w","y"], label="Stalk Color Below Ring")
            veil_color = gr.Dropdown(["o","w","y"], label="Veil Color")
            ring_number = gr.Dropdown(["o","t"], label="Ring Number")
            ring_type = gr.Dropdown(["f","l","n","p"], label="Ring Type")
            spore_print_color = gr.Dropdown(["h","k","n","o","r","u","w","y"], label="Spore Print Color")
            population = gr.Dropdown(["c","n","s","v","y"], label="Population")
            habitat = gr.Dropdown(["g","l","m","p","u","w"], label="Habitat")

            btn = gr.Button("🔍 Predict", variant="primary")

            output = gr.Markdown()

    btn.click(
        predict_mushroom,
        inputs=[
            cap_shape,
            cap_surface,
            cap_color,
            bruises,
            odor,
            gill_attachment,
            gill_spacing,
            gill_size,
            gill_color,
            stalk_shape,
            stalk_root,
            stalk_surface_above_ring,
            stalk_surface_below_ring,
            stalk_color_above_ring,
            stalk_color_below_ring,
            veil_color,
            ring_number,
            ring_type,
            spore_print_color,
            population,
            habitat,
        ],
        outputs=output,
    )

demo.launch()