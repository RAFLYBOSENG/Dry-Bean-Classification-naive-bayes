from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, precision_recall_fscore_support
import io
import base64
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static'

# Load dataset
df = pd.read_csv('dataset/Dry_Bean.csv')
le = LabelEncoder()
df['Class_Encoded'] = le.fit_transform(df['Class'])

# Split and scale data
X = df.drop(['Class', 'Class_Encoded'], axis=1)
y = df['Class_Encoded']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
clf = GaussianNB()
clf.fit(X_train_scaled, y_train)
y_pred = clf.predict(X_test_scaled)
y_pred_proba = clf.predict_proba(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)


def generate_plot():
    """Generate plot sebagai base64 string untuk ditampilkan di HTML"""
    fig = plt.figure(figsize=(10, 6))
    plt.close()
    return fig


@app.route('/')
def home():
    """Halaman utama"""
    return render_template('home.html')


@app.route('/dashboard')
def dashboard():
    """Dashboard - tampilkan informasi dataset"""
    stats = {
        'total_samples': len(df),
        'total_features': len(X.columns),
        'total_classes': len(le.classes_),
        'accuracy': f"{accuracy*100:.2f}%"
    }

    return render_template('dashboard.html', stats=stats)


@app.route('/plot/<plot_type>')
def plot(plot_type):
    """Generate plot berdasarkan tipe"""
    fig, ax = plt.subplots(figsize=(10, 6))

    if plot_type == 'area_distribution':
        sns.kdeplot(data=df, x='Area', hue='Class',
                    fill=True, palette='tab10', ax=ax)
        ax.set_title('KDE of Area Distribution by Class',
                     fontsize=14, fontweight='bold')
        ax.set_xlim(0, 400000)

    elif plot_type == 'perimeter_distribution':
        sns.kdeplot(data=df, x='Perimeter', hue='Class',
                    fill=True, palette='tab10', ax=ax)
        ax.set_title('KDE of Perimeter Distribution by Class',
                     fontsize=14, fontweight='bold')
        ax.set_xlim(0, 2000)

    elif plot_type == 'roundness_distribution':
        sns.kdeplot(data=df, x='roundness', hue='Class',
                    fill=True, palette='tab10', ax=ax)
        ax.set_title('KDE of Roundness Distribution by Class',
                     fontsize=14, fontweight='bold')

    elif plot_type == 'confusion_matrix':
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
        ax.set_title('Confusion Matrix - GaussianNB',
                     fontsize=14, fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')

    elif plot_type == 'class_distribution':
        class_counts = df['Class'].value_counts()
        class_counts.plot(kind='bar', ax=ax, color='steelblue')
        ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()

    # Convert plot to base64
    img = io.BytesIO()
    FigureCanvas(fig).print_png(img)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close(fig)

    return f'<img src="data:image/png;base64,{plot_url}" style="width: 100%; max-width: 800px;">'


@app.route('/results')
def results():
    """Halaman hasil model dan evaluasi"""
    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None)

    class_metrics = {}
    for i, class_name in enumerate(le.classes_):
        class_metrics[class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }

    # Calculate macro-averaged metrics
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='macro')

    results_data = {
        'accuracy': f"{accuracy*100:.2f}%",
        'macro_precision': f"{macro_precision:.4f}",
        'macro_recall': f"{macro_recall:.4f}",
        'macro_f1': f"{macro_f1:.4f}",
        'class_metrics': class_metrics,
        'total_test_samples': len(y_test),
        'correct_predictions': (y_pred == y_test).sum(),
        'wrong_predictions': (y_pred != y_test).sum()
    }

    return render_template('results.html', results=results_data)


@app.route('/api/class-metrics')
def class_metrics():
    """API endpoint untuk metrics per class"""
    class_report = classification_report(
        y_test, y_pred, target_names=le.classes_, output_dict=True)

    metrics_data = {}
    for class_name in le.classes_:
        if class_name in class_report:
            metrics_data[class_name] = {
                'precision': f"{class_report[class_name]['precision']:.3f}",
                'recall': f"{class_report[class_name]['recall']:.3f}",
                'f1-score': f"{class_report[class_name]['f1-score']:.3f}",
                'support': int(class_report[class_name]['support'])
            }

    return jsonify(metrics_data)


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint untuk prediksi data baru"""
    try:
        data = request.json
        features = np.array(data['features']).reshape(1, -1)
        features_scaled = scaler.transform(features)

        prediction = clf.predict(features_scaled)[0]
        probabilities = clf.predict_proba(features_scaled)[0]

        result = {
            'predicted_class': le.inverse_transform([prediction])[0],
            'confidence': float(max(probabilities)),
            'probabilities': {
                str(le.classes_[i]): float(prob)
                for i, prob in enumerate(probabilities)
            }
        }

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, host='localhost', port=5000)
