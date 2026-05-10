import torch
import torch.nn as nn
from torchvision import transforms, models
from transformers import AutoTokenizer, AutoModel
from PIL import Image
import torch.nn.functional as F
import os

# --- 1. CONFIGURATION ---
# ✅ EXACT path to your saved model
MODEL_PATH = r"C:\Projects\MedFuse_ff\model_3class_Lung_Opacity_Cardiomegaly_NoFinding.pth"

# ✅ The 3 classes your model learned (Order matters!)
# Based on your training code logic: D1, D2, No Finding
CLASSES = ['Lung Opacity', 'Cardiomegaly', 'No Finding']
NUM_CLASSES = len(CLASSES)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. MODEL DEFINITION (MUST Match Training Code Exactly) ---
class MultiModalModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # Image Encoder
        self.image_encoder = models.densenet121(weights=None) # Load structure only
        self.image_encoder.classifier = nn.Identity()
        self.img_fc = nn.Linear(1024, 512)
        
        # Text Encoder
        self.text_encoder = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", use_safetensors=True)
        self.txt_fc = nn.Linear(768, 512)

        # Fusion
        self.attention = nn.MultiheadAttention(embed_dim=512, num_heads=4, batch_first=True)
        
        # Classifier (3 Classes)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, img, text_inputs):
        img_feat = self.image_encoder(img)
        img_feat = self.img_fc(img_feat).unsqueeze(1)

        txt_out = self.text_encoder(**text_inputs)
        txt_feat = self.txt_fc(txt_out.pooler_output).unsqueeze(1)

        combined, _ = self.attention(img_feat, txt_feat, txt_feat)
        fused = (combined + img_feat + txt_feat).squeeze(1)

        return self.classifier(fused)

# --- 3. PREDICTOR CLASS ---
class MedicalPredictor:
    def __init__(self, model_path=MODEL_PATH):
        print(f"⏳ Loading Model from: {model_path}...")
        self.device = DEVICE
        
        # Load Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        
        # Initialize Model Architecture
        self.model = MultiModalModel(num_classes=NUM_CLASSES)
        
        # Load Trained Weights
        try:
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("✅ Weights loaded successfully.")
        except FileNotFoundError:
            print(f"❌ ERROR: Model file not found at {model_path}")
            raise
        except Exception as e:
            print(f"❌ ERROR loading weights: {e}")
            raise
        
        self.model.to(self.device)
        self.model.eval() # Set to inference mode (Important for BatchNorm/Dropout)
        
        # Define Image Transforms (Must match Validation transforms)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path, clinical_notes):
        # 1. Preprocess Image
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.transform(image).unsqueeze(0).to(self.device) # Add batch dim
        except Exception as e:
            return {"error": f"Image load failed: {str(e)}"}

        # 2. Preprocess Text
        # Handle empty text gracefully
        if not clinical_notes or clinical_notes.strip() == "":
            clinical_notes = "No report available."

        txt_enc = self.tokenizer(
            clinical_notes, 
            return_tensors="pt", 
            padding="max_length", 
            truncation=True, 
            max_length=128
        )
        txt_inputs = {k: v.to(self.device) for k, v in txt_enc.items()}

        # 3. Perform Inference
        with torch.no_grad():
            outputs = self.model(image_tensor, txt_inputs)
            probabilities = F.softmax(outputs, dim=1)
            
            # Get Top Prediction
            confidence, predicted_idx = torch.max(probabilities, 1)
            predicted_class = CLASSES[predicted_idx.item()]
            score = confidence.item()

        # 4. Return Structured Result
        return {
            "prediction": predicted_class,
            "confidence": f"{score:.2%}",
            "probabilities": {
                CLASSES[0]: float(probabilities[0][0]), # Lung Opacity
                CLASSES[1]: float(probabilities[0][1]), # Cardiomegaly
                CLASSES[2]: float(probabilities[0][2])  # No Finding
            }
        }

# --- 4. QUICK TEST (Runs only if you execute this file directly) ---
if __name__ == "__main__":
    predictor = MedicalPredictor()
    
    # Dummy test data
    print("\n🔎 Running Test Prediction...")
    # NOTE: You need a real image path here to test
    dummy_img_path = r"test_image.jpg" 
    dummy_text = "Patient shows no significant abnormalities."
    
    if os.path.exists(dummy_img_path):
        result = predictor.predict(dummy_img_path, dummy_text)
        print(result)
    else:
        print(f"⚠️ Test image not found at {dummy_img_path}. Please provide a valid path to test.")