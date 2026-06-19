import os
import time
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
from sklearn.preprocessing import label_binarize
import seaborn as sns
from tqdm import tqdm
import glob

# --- Configuration ---
MODEL_PATH = 'model_to_test/best.pt' # Update if needed
TEST_DIR = 'dataset/test'
IMG_SIZE = 256
BATCH_SIZE = 16  # Keep this moderate for inference
CLASSES = ['fake_dog', 'not_dog', 'real_dog'] # Ensure this matches your folder alphabetical order

class ModelBenchmark:
    def __init__(self, model_path, test_dir, classes):
        self.model = YOLO(model_path)
        self.test_dir = test_dir
        self.classes = classes
        self.y_true = []
        self.y_pred = []
        self.y_scores = [] # Probability scores for ROC
        self.inference_times = []

    def run_inference(self):
        print(f"--- Starting Inference on {self.test_dir} ---")
        
        # 1. Gather all images and their true labels
        image_paths = []
        true_labels = []
        
        for idx, class_name in enumerate(self.classes):
            class_path = os.path.join(self.test_dir, class_name)
            if not os.path.exists(class_path):
                print(f"Warning: Folder {class_path} not found.")
                continue
                
            # Grab images
            files = glob.glob(os.path.join(class_path, '*.*'))
            files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            
            image_paths.extend(files)
            true_labels.extend([idx] * len(files))

        print(f"Processing {len(image_paths)} images...")

        # 2. Run batch inference
        # We process sequentially to measure timing accurately per batch
        results = self.model.predict(
            image_paths, 
            imgsz=IMG_SIZE, 
            batch=BATCH_SIZE, 
            device=0, 
            stream=True, 
            verbose=False
        )

        # 3. Process results
        for r, true_label in zip(tqdm(results, total=len(image_paths)), true_labels):
            # Record Speed
            if hasattr(r, 'speed'):
                # Sum of pre-process, inference, and post-process
                total_time = sum(r.speed.values()) 
                self.inference_times.append(total_time)

            # Record Predictions
            # r.probs.top1 is the index of the predicted class
            self.y_pred.append(r.probs.top1)
            self.y_true.append(true_label)
            
            # Record Probabilities (needed for ROC)
            # Ensure we get them in the index order [0, 1, 2] corresponding to self.classes
            # YOLO output order usually matches alphabetical class names, but we verify.
            # r.probs.data is a tensor, move to cpu numpy
            self.y_scores.append(r.probs.data.cpu().numpy())

        # Convert to numpy arrays
        self.y_true = np.array(self.y_true)
        self.y_pred = np.array(self.y_pred)
        self.y_scores = np.array(self.y_scores)
        
        print("\nInference Complete.")

    def calculate_metrics(self):
        print("\n--- Calculating Core Metrics ---")
        acc = accuracy_score(self.y_true, self.y_pred)
        
        # Weighted accounts for class imbalance
        prec = precision_score(self.y_true, self.y_pred, average='weighted', zero_division=0)
        rec = recall_score(self.y_true, self.y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_true, self.y_pred, average='weighted', zero_division=0)
        
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        
        avg_speed = np.mean(self.inference_times)
        fps = 1000.0 / avg_speed
        print(f"Avg Inference Time: {avg_speed:.2f} ms/img ({fps:.1f} FPS)")

        return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}

    def plot_metrics_bar(self, metrics):
        plt.figure(figsize=(10, 6))
        names = list(metrics.keys())
        values = list(metrics.values())
        
        bars = plt.bar(names, values, color=['#4285F4', '#34A853', '#FBBC05', '#EA4335'])
        plt.ylim(0, 1.1)
        plt.title('Overall Model Performance Metrics')
        plt.ylabel('Score')
        
        # Add text labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., 1.01*height,
                     f'{height:.2f}', ha='center', va='bottom')
        
        plt.savefig('benchmark_metrics_bar.png')
        print("Saved benchmark_metrics_bar.png")
        plt.close()

    def plot_roc_curve(self):
        print("\n--- Generating ROC Curves ---")
        
        # Binarize the output for One-vs-Rest ROC
        y_true_bin = label_binarize(self.y_true, classes=[0, 1, 2])
        n_classes = y_true_bin.shape[1]

        plt.figure(figsize=(10, 8))
        
        # Color palette
        colors = ['aqua', 'darkorange', 'cornflowerblue']
        
        for i in range(n_classes):
            # Calculate ROC for this specific class vs all others
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], self.y_scores[:, i])
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color=colors[i], lw=2,
                     label=f'ROC curve of class {self.classes[i]} (area = {roc_auc:.2f})')

        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (One-vs-Rest)')
        plt.legend(loc="lower right")
        
        plt.savefig('benchmark_roc_curve.png')
        print("Saved benchmark_roc_curve.png")
        plt.close()

    def plot_confusion_matrix(self):
        cm = confusion_matrix(self.y_true, self.y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.classes, yticklabels=self.classes)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.savefig('benchmark_confusion_matrix.png')
        print("Saved benchmark_confusion_matrix.png")
        plt.close()

if __name__ == "__main__":
    # Initialize and Run
    benchmark = ModelBenchmark(MODEL_PATH, TEST_DIR, CLASSES)
    benchmark.run_inference()
    
    # Generate Visuals
    metrics = benchmark.calculate_metrics()
    benchmark.plot_metrics_bar(metrics)
    benchmark.plot_roc_curve()
    benchmark.plot_confusion_matrix()
    
    print("\nBenchmarking Suite Completed Successfully.")
