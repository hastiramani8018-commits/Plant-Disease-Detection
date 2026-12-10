import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# CNN Model
class PlantCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load dataset classes
@st.cache_resource
def load_model():

    train_path = "dataset_split/train"
    model_path = "model/plant_disease_model.pth"

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            "Training dataset folder not found!"
        )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Trained model file not found!"
        )

    dataset = datasets.ImageFolder(train_path)
    classes = dataset.classes

    model = PlantCNN(len(classes)).to(device)

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model, classes


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# Website design
# ================= CUSTOM UI DESIGN =================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F4FAF5;
}

/* Main Container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Main Headings */
h1 {
    color: #176B3A !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

h2 {
    color: #205C38 !important;
    font-size: 27px !important;
    font-weight: 700 !important;
}

h3 {
    color: #287447 !important;
    font-size: 22px !important;
    font-weight: 650 !important;
}

/* Normal Text */
p, label {
    color: #374C3D;
    font-size: 16px;
}

/* Upload Box */
[data-testid="stFileUploader"] {
    background-color: #EAF5EC;
    padding: 15px;
    border: 1px solid #B7DCC0;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background-color: #218447;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 24px;
    font-size: 17px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #145C30;
    color: white;
    border: none;
}

/* Success Message */
[data-testid="stAlert"] {
    border-radius: 12px;
    font-size: 17px;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 14px;
}

/* Divider */
hr {
    border-color: #C8DFCE;
}

</style>
""", unsafe_allow_html=True)

# ================================================


st.markdown(
    '<p class="main-title">🌿 Plant Disease Detection System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI Based Plant Leaf Disease Identification using PyTorch CNN</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Upload Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Plant Leaf",
            use_container_width=True
        )

    with col2:

        if st.button("🔍 Detect Disease", type="primary"):

            try:
                model, classes = load_model()

                input_tensor = transform(image)
                input_tensor = input_tensor.unsqueeze(0)
                input_tensor = input_tensor.to(device)

                with torch.no_grad():

                    outputs = model(input_tensor)

                    probabilities = torch.softmax(
                        outputs, dim=1
                    )

                    confidence, predicted = torch.max(
                        probabilities, 1
                    )

                disease = classes[predicted.item()]
                confidence_value = confidence.item() * 100

                st.divider()

                st.subheader("Prediction Result")

                if "healthy" in disease.lower():

                    st.success(
                        "🌱 Plant is Healthy!"
                    )

                else:

                    st.error(
                        "⚠️ Possible Plant Disease Detected!"
                    )

                st.write(
                    "**Predicted Class:**",
                    disease.replace("_", " ")
                )

                st.write(
                    f"**Prediction Confidence:** {confidence_value:.2f}%"
                )

                st.progress(float(confidence.item()))

                st.subheader("Top 3 Predictions")

                top_values, top_indices = torch.topk(
                    probabilities[0],
                    min(3, len(classes))
                )

                for score, index in zip(
                    top_values, top_indices
                ):

                    st.write(
                        f"{classes[index.item()].replace('_', ' ')}"
                        f" — {score.item()*100:.2f}%"
                    )

                st.caption(
                    "AI predictions are not a substitute for "
                    "professional plant diagnosis."
                )

            except Exception as e:

                st.error(f"Prediction Error: {e}")


st.divider()

st.markdown(
    "<center>Plant Disease Detection Project | "
    "Developed using Python and PyTorch</center>",
    unsafe_allow_html=True
)