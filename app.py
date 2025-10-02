import os
from flask import Flask, render_template, request, send_from_directory, jsonify 
from ultralytics import YOLO
import time
import glob 
MODEL_PATH = 'best.pt'
try:
    model = YOLO(MODEL_PATH) 
except Exception as e:
    print(f"ERROR: Cannot load model from {MODEL_PATH}. Check file existence and path.")
    model = None 

app = Flask(__name__) 
RESULT_FOLDER_NAME = 'web_results' 
app.config['RESULT_FOLDER'] = os.path.join('runs/predict', RESULT_FOLDER_NAME)

os.makedirs(os.path.join(app.root_path, 'uploads'), exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    """แสดงหน้าหลักสำหรับอัปโหลดรูปภาพ"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """รับไฟล์ที่อัปโหลดและทำ Prediction (ส่งผลลัพธ์เป็น JSON)"""
    
    if 'file' not in request.files:
        return jsonify({"error": "กรุณาเลือกไฟล์รูปภาพ"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "กรุณาเลือกไฟล์รูปภาพ"}), 400

    if model is None:
        return jsonify({"error": "โมเดล (best.pt) โหลดไม่สำเร็จ กรุณาตรวจสอบไฟล์"}), 500

    if file:
        filepath = None
        try:
            timestamp = int(time.time())
            original_filename = file.filename
            filename_to_save = f"{timestamp}_{original_filename}"
            filepath = os.path.join(app.root_path, 'uploads', filename_to_save)
            
           
            file.save(filepath)
            
           
            results = model.predict(
                source=filepath, 
                save=True, 
                project='runs/predict', 
                name=RESULT_FOLDER_NAME, 
                exist_ok=True 
            )
            
            result_save_dir = os.path.join(os.getcwd(), 'runs/predict', RESULT_FOLDER_NAME)
            
            search_pattern = os.path.join(result_save_dir, '*')
            list_of_files = glob.glob(search_pattern)

            if not list_of_files:
                raise Exception("YOLOv8 ประมวลผลเสร็จสิ้น แต่ไม่พบบันทึกไฟล์ผลลัพธ์ในโฟลเดอร์")

            latest_file = max(list_of_files, key=os.path.getctime)
            result_filename = os.path.basename(latest_file)

            return jsonify({"result_image": result_filename, "message": "ตรวจพบสายพันธุ์สุนัขในภาพแล้ว!"})
            
        except Exception as e:
            error_message = f"เกิดข้อผิดพลาดในการประมวลผล: {str(e)}"
            return jsonify({"error": error_message}), 500
        finally:
            
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath) 
                except Exception as cleanup_e:
                    print(f"Warning: Failed to remove uploaded file {filepath}. {cleanup_e}")


@app.route(f'/runs/predict/{RESULT_FOLDER_NAME}/<filename>')
def serve_result(filename):
    """ส่งไฟล์ผลลัพธ์ที่ YOLO บันทึกไว้ไปแสดงในเบราว์เซอร์"""
    full_path = os.path.join(os.getcwd(), 'runs/predict', RESULT_FOLDER_NAME)
    return send_from_directory(full_path, filename)


