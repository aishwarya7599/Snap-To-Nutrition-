import gradio as gr
import pandas as pd
from PIL import Image
import torch
import open_clip

labels = [l.strip() for l in open("labels.txt").read().splitlines()]
nutri = pd.read_csv("nutrition.csv").set_index("item")

device = "cuda" if torch.cuda.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model = model.to(device).eval()

prompts = [f"a photo of a {x}" for x in labels]
with torch.no_grad():
    text = tokenizer(prompts)
    text_features = model.encode_text(text.to(device))
    text_features /= text_features.norm(dim=-1, keepdim=True)

def predict(image, serving_grams):
    img = preprocess(Image.fromarray(image)).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(img)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        sims = (100.0 * image_features @ text_features.T).softmax(dim=-1).squeeze(0)

    topk = torch.topk(sims, k=3)
    top_labels = [labels[i] for i in topk.indices.tolist()]
    top_scores = [float(s) for s in topk.values.tolist()]

    pred = top_labels[0]
    response = []
    if pred in nutri.index:
        base = nutri.loc[pred]
        scale = serving_grams / float(base["serving_g"])
        response.append({
            "item": pred,
            "confidence": round(top_scores[0],3),
            "per_serving_g": serving_grams,
            "calories": round(base["calories"]*scale,1),
            "protein_g": round(base["protein_g"]*scale,2),
            "carbs_g": round(base["carbs_g"]*scale,2),
            "fat_g": round(base["fat_g"]*scale,2),
            "fiber_g": round(base["fiber_g"]*scale,2),
            "sugar_g": round(base["sugar_g"]*scale,2)
        })
    else:
        response.append({"item": pred, "confidence": round(top_scores[0],3)})

    table = pd.DataFrame(response)
    return pred, table

demo = gr.Interface(
    fn=predict,
    inputs=[gr.Image(type="numpy", label="Upload a food photo"),
            gr.Slider(20, 500, value=100, step=10, label="Serving (g)")],
    outputs=[gr.Textbox(label="Prediction"), gr.Dataframe(label="Nutrition Info")],
    title="Snap-to-Nutrition",
    description="Upload a fruit/veg/nut photo → model guesses item and shows nutrition per serving."
)

if __name__ == "__main__":
    demo.launch()
