import os
import sys

def convert_model():
    print("Loading TensorFlow to convert model...")
    try:
        import tensorflow as tf
        import tf2onnx
    except ImportError:
        print("Error: tf2onnx or tensorflow is not installed. Run 'pip install tensorflow tf2onnx'")
        sys.exit(1)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "backend", "plant_disease_model.keras")
    out_path = os.path.join(base_dir, "backend", "plant_disease_model.onnx")
    
    if not os.path.exists(model_path):
        print(f"Error: Keras model not found at {model_path}")
        sys.exit(1)
        
    print(f"Loading Keras model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print("Converting to ONNX format...")
    spec = (tf.TensorSpec((None, 128, 128, 3), tf.float32, name="input"),)
    
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=out_path)
    print(f"Success! ONNX model saved to {out_path}")
    print("You can now remove TensorFlow from your production environment.")

if __name__ == "__main__":
    convert_model()
