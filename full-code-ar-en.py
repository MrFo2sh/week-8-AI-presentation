# 📝 الكود الكامل - MNIST Handwritten Digit Classifier
# Complete Code - تصنيف الأرقام المكتوبة بخط اليد

"""
مشروع تصنيف الأرقام المكتوبة بخط اليد باستخدام الشبكات العصبية
Handwritten Digit Classification using Neural Networks

المؤلف / Author: AI Student
التاريخ / Date: November 30, 2025
الدقة المتوقعة / Expected Accuracy: 97-98%
"""

# ═══════════════════════════════════════════════════════════════════════
# القسم 1: استيراد المكتبات
# Section 1: Import Libraries
# ═══════════════════════════════════════════════════════════════════════

# المكتبات الأساسية / Basic Libraries
import numpy as np                      # للحسابات الرياضية / For mathematical operations
import matplotlib.pyplot as plt         # لرسم الصور والرسوم البيانية / For plotting
from sklearn.model_selection import KFold  # للتحقق المتقاطع / For cross-validation

# مكتبات TensorFlow و Keras / TensorFlow and Keras Libraries
import tensorflow as tf                              # إطار العمل الرئيسي / Main framework
from tensorflow.keras.datasets import mnist          # قاعدة بيانات MNIST / MNIST dataset
from tensorflow.keras.models import Sequential       # نموذج تسلسلي / Sequential model
from tensorflow.keras.layers import Dense, Dropout   # الطبقات / Layers
from tensorflow.keras.utils import to_categorical    # لترميز one-hot / For one-hot encoding
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # دوال رد الفعل / Callbacks

# إعداد البذرة العشوائية للحصول على نتائج قابلة للتكرار
# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("✅ تم تحميل جميع المكتبات بنجاح!")
print("✅ All libraries loaded successfully!")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 2: تحميل البيانات
# Section 2: Load Data
# ═══════════════════════════════════════════════════════════════════════

print("\n📦 جاري تحميل بيانات MNIST...")
print("📦 Loading MNIST data...")

# تحميل البيانات من مكتبة Keras
# Load data from Keras library
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# عرض معلومات البيانات / Display data information
print(f"\n📊 معلومات البيانات / Data Information:")
print(f"   - صور التدريب / Training images: {X_train.shape}")
print(f"   - تسميات التدريب / Training labels: {y_train.shape}")
print(f"   - صور الاختبار / Test images: {X_test.shape}")
print(f"   - تسميات الاختبار / Test labels: {y_test.shape}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 3: استكشاف البيانات
# Section 3: Data Exploration
# ═══════════════════════════════════════════════════════════════════════

print("\n🔍 استكشاف البيانات...")
print("🔍 Exploring data...")

# عرض بعض الأمثلة من البيانات / Display some examples
def show_samples(X, y, n_samples=9):
    """
    عرض عينات من الصور
    Display sample images
    
    المعاملات / Parameters:
        X: مصفوفة الصور / Image array
        y: مصفوفة التسميات / Label array
        n_samples: عدد العينات / Number of samples
    """
    plt.figure(figsize=(10, 10))
    for i in range(n_samples):
        plt.subplot(3, 3, i + 1)
        plt.imshow(X[i], cmap='gray')
        plt.title(f'الرقم / Digit: {y[i]}', fontsize=14)
        plt.axis('off')
    
    plt.suptitle('عينات من بيانات MNIST / MNIST Data Samples', fontsize=16)
    plt.tight_layout()
    plt.savefig('mnist_samples.png', dpi=150, bbox_inches='tight')
    print("   ✅ تم حفظ الصور في: mnist_samples.png")
    print("   ✅ Images saved to: mnist_samples.png")
    plt.show()

# عرض 9 صور عشوائية / Show 9 random images
random_indices = np.random.randint(0, len(X_train), 9)
show_samples(X_train[random_indices], y_train[random_indices])

# عرض توزيع الفئات / Display class distribution
print("\n📊 توزيع الأرقام / Digit Distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for digit, count in zip(unique, counts):
    bar = '█' * (count // 500)
    print(f"   الرقم {digit} / Digit {digit}: {bar} ({count} صورة / images)")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 4: معالجة البيانات
# Section 4: Data Preprocessing
# ═══════════════════════════════════════════════════════════════════════

print("\n🔧 معالجة البيانات...")
print("🔧 Preprocessing data...")

# الخطوة 1: التطبيع (تحويل القيم من 0-255 إلى 0-1)
# Step 1: Normalization (convert values from 0-255 to 0-1)
print("\n   1️⃣ التطبيع / Normalization")
print(f"      قبل / Before: min={X_train.min()}, max={X_train.max()}")

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

print(f"      بعد / After: min={X_train.min()}, max={X_train.max()}")

# الخطوة 2: التسطيح (تحويل 28x28 إلى 784)
# Step 2: Flattening (convert 28x28 to 784)
print("\n   2️⃣ التسطيح / Flattening")
print(f"      قبل / Before: {X_train.shape}")

X_train = X_train.reshape((X_train.shape[0], -1))
X_test = X_test.reshape((X_test.shape[0], -1))

print(f"      بعد / After: {X_train.shape}")

# الخطوة 3: ترميز One-Hot
# Step 3: One-Hot Encoding
print("\n   3️⃣ ترميز One-Hot / One-Hot Encoding")
print(f"      قبل / Before: y_train[0] = {y_train[0]}")

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

print(f"      بعد / After: y_train[0] = {y_train[0]}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 5: بناء النموذج
# Section 5: Build Model
# ═══════════════════════════════════════════════════════════════════════

print("\n🏗️ بناء النموذج...")
print("🏗️ Building model...")

def build_model(add_dropout=False, dropout_rate=0.2):
    """
    بناء شبكة عصبية متعددة الطبقات
    Build a Multi-Layer Perceptron (MLP)
    
    المعاملات / Parameters:
        add_dropout: إضافة Dropout للتنظيم / Add dropout for regularization
        dropout_rate: معدل الـDropout / Dropout rate
    
    المخرجات / Returns:
        model: النموذج المبني / Built model
    """
    model = Sequential(name='MNIST_MLP')
    
    # الطبقة المخفية الأولى / First Hidden Layer
    # 128 عصبون، دالة تفعيل ReLU / 128 neurons, ReLU activation
    model.add(Dense(128, activation='relu', input_shape=(784,), name='hidden_1'))
    
    if add_dropout:
        model.add(Dropout(dropout_rate, name='dropout_1'))
    
    # الطبقة المخفية الثانية / Second Hidden Layer
    # 64 عصبون، دالة تفعيل ReLU / 64 neurons, ReLU activation
    model.add(Dense(64, activation='relu', name='hidden_2'))
    
    if add_dropout:
        model.add(Dropout(dropout_rate, name='dropout_2'))
    
    # طبقة المخرجات / Output Layer
    # 10 أعصاب (للأرقام 0-9)، دالة تفعيل Softmax
    # 10 neurons (for digits 0-9), Softmax activation
    model.add(Dense(10, activation='softmax', name='output'))
    
    return model

# بناء النموذج الأساسي / Build basic model
model = build_model(add_dropout=False)

# عرض ملخص النموذج / Display model summary
print("\n📋 ملخص النموذج / Model Summary:")
model.summary()

# حساب عدد المعاملات / Calculate number of parameters
total_params = model.count_params()
print(f"\n📊 إجمالي المعاملات / Total Parameters: {total_params:,}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 6: تجميع النموذج
# Section 6: Compile Model
# ═══════════════════════════════════════════════════════════════════════

print("\n⚙️ تجميع النموذج...")
print("⚙️ Compiling model...")

# تجميع النموذج بالمحسن والخسارة والمقاييس
# Compile model with optimizer, loss, and metrics
model.compile(
    optimizer='adam',                      # محسن Adam / Adam optimizer
    loss='categorical_crossentropy',       # دالة الخسارة / Loss function
    metrics=['accuracy']                   # مقياس الدقة / Accuracy metric
)

print("   ✅ تم تجميع النموذج بنجاح!")
print("   ✅ Model compiled successfully!")
print("   - المحسن / Optimizer: Adam")
print("   - دالة الخسارة / Loss: Categorical Cross-Entropy")
print("   - المقاييس / Metrics: Accuracy")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 7: تدريب النموذج
# Section 7: Train Model
# ═══════════════════════════════════════════════════════════════════════

print("\n🎓 بدء التدريب...")
print("🎓 Starting training...")

# إعداد دوال رد الفعل (Callbacks) / Setup callbacks
early_stop = EarlyStopping(
    monitor='val_loss',           # مراقبة خسارة التحقق / Monitor validation loss
    patience=3,                   # الانتظار 3 epochs / Wait 3 epochs
    restore_best_weights=True,    # استعادة أفضل أوزان / Restore best weights
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',           # مراقبة خسارة التحقق / Monitor validation loss
    factor=0.5,                   # تقليل معدل التعلم للنصف / Reduce learning rate by half
    patience=2,                   # الانتظار 2 epochs / Wait 2 epochs
    min_lr=0.00001,              # أقل معدل تعلم / Minimum learning rate
    verbose=1
)

# تدريب النموذج / Train the model
print("\n⏳ جاري التدريب (قد يستغرق 2-3 دقيقة)...")
print("⏳ Training in progress (may take 2-3 minutes)...")

history = model.fit(
    X_train, y_train,                    # بيانات التدريب / Training data
    epochs=15,                           # عدد الـepochs / Number of epochs
    batch_size=32,                       # حجم الدفعة / Batch size
    validation_split=0.2,                # 20% للتحقق / 20% for validation
    callbacks=[early_stop, reduce_lr],   # دوال رد الفعل / Callbacks
    verbose=1
)

print("\n✅ انتهى التدريب!")
print("✅ Training completed!")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 8: تصور نتائج التدريب
# Section 8: Visualize Training Results
# ═══════════════════════════════════════════════════════════════════════

print("\n📊 رسم منحنيات التدريب...")
print("📊 Plotting training curves...")

def plot_training_history(history):
    """
    رسم منحنيات التدريب والتحقق
    Plot training and validation curves
    
    المعاملات / Parameters:
        history: سجل التدريب / Training history
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # الرسم 1: الدقة / Plot 1: Accuracy
    axes[0].plot(history.history['accuracy'], 'b-', label='دقة التدريب / Training', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], 'r-', label='دقة التحقق / Validation', linewidth=2)
    axes[0].set_title('دقة النموذج / Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('الدقة / Accuracy', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # الرسم 2: الخسارة / Plot 2: Loss
    axes[1].plot(history.history['loss'], 'b-', label='خسارة التدريب / Training', linewidth=2)
    axes[1].plot(history.history['val_loss'], 'r-', label='خسارة التحقق / Validation', linewidth=2)
    axes[1].set_title('خسارة النموذج / Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('الخسارة / Loss', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("   ✅ تم حفظ الرسم في: training_history.png")
    print("   ✅ Plot saved to: training_history.png")
    plt.show()

# رسم المنحنيات / Plot curves
plot_training_history(history)

# عرض النتائج النهائية / Display final results
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]

print(f"\n📊 النتائج النهائية للتدريب / Final Training Results:")
print(f"   - دقة التدريب / Training Accuracy: {final_train_acc*100:.2f}%")
print(f"   - دقة التحقق / Validation Accuracy: {final_val_acc*100:.2f}%")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 9: تقييم النموذج
# Section 9: Evaluate Model
# ═══════════════════════════════════════════════════════════════════════

print("\n🧪 تقييم النموذج على بيانات الاختبار...")
print("🧪 Evaluating model on test data...")

# تقييم على بيانات الاختبار / Evaluate on test data
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

print("\n" + "=" * 60)
print("📊 نتائج الاختبار النهائي / Final Test Results")
print("=" * 60)
print(f"✅ دقة الاختبار / Test Accuracy: {test_acc*100:.2f}%")
print(f"❌ خسارة الاختبار / Test Loss: {test_loss:.4f}")
print(f"📈 الصور الصحيحة / Correct Images: {int(test_acc * len(X_test))} / {len(X_test)}")
print(f"📉 الصور الخاطئة / Incorrect Images: {int((1-test_acc) * len(X_test))} / {len(X_test)}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 10: التوقعات وتحليل الأخطاء
# Section 10: Predictions and Error Analysis
# ═══════════════════════════════════════════════════════════════════════

print("\n🔮 إجراء التوقعات...")
print("🔮 Making predictions...")

# الحصول على التوقعات / Get predictions
predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)
true_labels = np.argmax(y_test, axis=1)

# إيجاد الأخطاء / Find errors
errors = np.where(predicted_labels != true_labels)[0]

print(f"\n📊 تحليل النتائج / Results Analysis:")
print(f"   - إجمالي الصور / Total Images: {len(X_test)}")
print(f"   - التوقعات الصحيحة / Correct Predictions: {len(X_test) - len(errors)}")
print(f"   - التوقعات الخاطئة / Incorrect Predictions: {len(errors)}")
print(f"   - نسبة الخطأ / Error Rate: {len(errors)/len(X_test)*100:.2f}%")

def show_predictions(X, y_true, y_pred, n_samples=9, show_correct=False):
    """
    عرض التوقعات
    Display predictions
    
    المعاملات / Parameters:
        X: الصور / Images
        y_true: التسميات الحقيقية / True labels
        y_pred: التسميات المتوقعة / Predicted labels
        n_samples: عدد العينات / Number of samples
        show_correct: عرض الصحيحة أم الخاطئة / Show correct or incorrect
    """
    if show_correct:
        indices = np.where(y_pred == y_true)[0]
        title = 'توقعات صحيحة / Correct Predictions ✅'
        color = 'green'
    else:
        indices = np.where(y_pred != y_true)[0]
        title = 'توقعات خاطئة / Incorrect Predictions ❌'
        color = 'red'
    
    if len(indices) == 0:
        print(f"   ⚠️ لا توجد أمثلة {'صحيحة' if show_correct else 'خاطئة'}!")
        print(f"   ⚠️ No {'correct' if show_correct else 'incorrect'} examples found!")
        return
    
    # اختر عينات عشوائية / Select random samples
    n_samples = min(n_samples, len(indices))
    sample_indices = np.random.choice(indices, n_samples, replace=False)
    
    plt.figure(figsize=(12, 8))
    for i, idx in enumerate(sample_indices):
        plt.subplot(3, 3, i + 1)
        image = X[idx].reshape(28, 28)
        plt.imshow(image, cmap='gray')
        plt.title(f'الحقيقي / True: {y_true[idx]}\n'
                 f'التوقع / Pred: {y_pred[idx]}', 
                 fontsize=12, color=color)
        plt.axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold', color=color)
    plt.tight_layout()
    filename = 'correct_predictions.png' if show_correct else 'incorrect_predictions.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"   ✅ تم حفظ الصور في: {filename}")
    print(f"   ✅ Images saved to: {filename}")
    plt.show()

# عرض التوقعات الخاطئة / Show incorrect predictions
print("\n❌ عرض التوقعات الخاطئة...")
print("❌ Showing incorrect predictions...")
show_predictions(X_test, true_labels, predicted_labels, n_samples=9, show_correct=False)

# عرض التوقعات الصحيحة / Show correct predictions
print("\n✅ عرض التوقعات الصحيحة...")
print("✅ Showing correct predictions...")
show_predictions(X_test, true_labels, predicted_labels, n_samples=9, show_correct=True)

# ═══════════════════════════════════════════════════════════════════════
# القسم 11: مصفوفة الارتباك (Confusion Matrix)
# Section 11: Confusion Matrix
# ═══════════════════════════════════════════════════════════════════════

print("\n📊 إنشاء مصفوفة الارتباك...")
print("📊 Creating confusion matrix...")

from sklearn.metrics import confusion_matrix
import seaborn as sns

# حساب مصفوفة الارتباك / Calculate confusion matrix
cm = confusion_matrix(true_labels, predicted_labels)

# رسم مصفوفة الارتباك / Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True, 
            xticklabels=range(10), yticklabels=range(10))
plt.title('مصفوفة الارتباك / Confusion Matrix', fontsize=16, fontweight='bold')
plt.xlabel('التوقع / Predicted Label', fontsize=12)
plt.ylabel('الحقيقي / True Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ تم حفظ مصفوفة الارتباك في: confusion_matrix.png")
print("   ✅ Confusion matrix saved to: confusion_matrix.png")
plt.show()

# تحليل الأخطاء لكل رقم / Error analysis per digit
print("\n📊 تحليل الأخطاء لكل رقم / Error Analysis per Digit:")
print("-" * 60)
for digit in range(10):
    digit_indices = np.where(true_labels == digit)[0]
    digit_correct = np.sum(predicted_labels[digit_indices] == digit)
    digit_total = len(digit_indices)
    digit_accuracy = digit_correct / digit_total * 100
    
    bar = '█' * int(digit_accuracy / 5)
    print(f"الرقم {digit} / Digit {digit}: {bar} {digit_accuracy:.1f}% "
          f"({digit_correct}/{digit_total})")

print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 12: التحقق المتقاطع (Cross-Validation)
# Section 12: Cross-Validation
# ═══════════════════════════════════════════════════════════════════════

print("\n🔄 إجراء التحقق المتقاطع (5 أضعاف)...")
print("🔄 Performing 5-fold cross-validation...")
print("⏳ هذا قد يستغرق 10-15 دقيقة...")
print("⏳ This may take 10-15 minutes...")

# دمج بيانات التدريب والاختبار / Combine training and test data
X_full = np.concatenate((X_train, X_test), axis=0)
y_full = np.concatenate((y_train, y_test), axis=0)

# إعداد K-Fold / Setup K-Fold
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

print("\n" + "=" * 60)
fold_num = 1

for train_idx, val_idx in kfold.split(X_full):
    print(f"\n📌 الضعف {fold_num}/5 / Fold {fold_num}/5")
    print("-" * 60)
    
    # تقسيم البيانات / Split data
    X_cv_train, X_cv_val = X_full[train_idx], X_full[val_idx]
    y_cv_train, y_cv_val = y_full[train_idx], y_full[val_idx]
    
    # بناء وتجميع نموذج جديد / Build and compile new model
    cv_model = build_model(add_dropout=True, dropout_rate=0.2)
    cv_model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # تدريب النموذج / Train model
    print("   ⏳ جاري التدريب...")
    print("   ⏳ Training...")
    cv_history = cv_model.fit(
        X_cv_train, y_cv_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_cv_val, y_cv_val),
        verbose=0
    )
    
    # تقييم النموذج / Evaluate model
    _, cv_acc = cv_model.evaluate(X_cv_val, y_cv_val, verbose=0)
    cv_scores.append(cv_acc)
    
    print(f"   ✅ الدقة / Accuracy: {cv_acc*100:.2f}%")
    
    fold_num += 1

# حساب الإحصائيات / Calculate statistics
mean_cv_score = np.mean(cv_scores)
std_cv_score = np.std(cv_scores)

print("\n" + "=" * 60)
print("📊 نتائج التحقق المتقاطع / Cross-Validation Results")
print("=" * 60)
print(f"✅ متوسط الدقة / Mean Accuracy: {mean_cv_score*100:.2f}%")
print(f"📏 الانحراف المعياري / Std Deviation: ±{std_cv_score*100:.2f}%")
print(f"📈 أعلى دقة / Highest Accuracy: {np.max(cv_scores)*100:.2f}%")
print(f"📉 أدنى دقة / Lowest Accuracy: {np.min(cv_scores)*100:.2f}%")

# رسم نتائج التحقق المتقاطع / Plot CV results
plt.figure(figsize=(10, 6))
plt.bar(range(1, 6), [s*100 for s in cv_scores], color='skyblue', edgecolor='navy', linewidth=2)
plt.axhline(y=mean_cv_score*100, color='red', linestyle='--', linewidth=2, 
            label=f'المتوسط / Mean: {mean_cv_score*100:.2f}%')
plt.xlabel('رقم الضعف / Fold Number', fontsize=12)
plt.ylabel('الدقة (%) / Accuracy (%)', fontsize=12)
plt.title('نتائج التحقق المتقاطع / Cross-Validation Results', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('cross_validation_results.png', dpi=150, bbox_inches='tight')
print("\n✅ تم حفظ الرسم في: cross_validation_results.png")
print("✅ Plot saved to: cross_validation_results.png")
plt.show()

print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 13: اختبار تفاعلي
# Section 13: Interactive Testing
# ═══════════════════════════════════════════════════════════════════════

print("\n🎮 اختبار تفاعلي...")
print("🎮 Interactive testing...")

def test_random_sample():
    """
    اختبار عينة عشوائية وعرض التفاصيل
    Test a random sample and show details
    """
    # اختر صورة عشوائية / Select random image
    idx = np.random.randint(0, len(X_test))
    test_image = X_test[idx:idx+1]
    
    # احصل على التوقع / Get prediction
    prediction = model.predict(test_image, verbose=0)
    predicted_label = np.argmax(prediction)
    true_label = np.argmax(y_test[idx])
    confidence = np.max(prediction) * 100
    
    # عرض الصورة والنتائج / Display image and results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # الصورة / Image
    ax1.imshow(test_image.reshape(28, 28), cmap='gray')
    ax1.set_title(f'الرقم الحقيقي / True Digit: {true_label}\n'
                 f'التوقع / Prediction: {predicted_label}\n'
                 f'الثقة / Confidence: {confidence:.1f}%',
                 fontsize=14, fontweight='bold',
                 color='green' if predicted_label == true_label else 'red')
    ax1.axis('off')
    
    # الاحتماليات / Probabilities
    probabilities = prediction[0] * 100
    colors = ['green' if i == predicted_label else 'skyblue' for i in range(10)]
    ax2.barh(range(10), probabilities, color=colors, edgecolor='navy', linewidth=1.5)
    ax2.set_yticks(range(10))
    ax2.set_yticklabels([f'الرقم {i} / Digit {i}' for i in range(10)])
    ax2.set_xlabel('الاحتمالية (%) / Probability (%)', fontsize=12)
    ax2.set_title('توزيع الاحتماليات / Probability Distribution', 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # إضافة القيم على الأعمدة / Add values on bars
    for i, prob in enumerate(probabilities):
        ax2.text(prob + 1, i, f'{prob:.1f}%', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('interactive_test.png', dpi=150, bbox_inches='tight')
    print(f"\n   ✅ تم حفظ النتيجة في: interactive_test.png")
    print(f"   ✅ Result saved to: interactive_test.png")
    plt.show()
    
    # عرض تفاصيل نصية / Display text details
    print("\n" + "=" * 60)
    print("🔍 تفاصيل التوقع / Prediction Details")
    print("=" * 60)
    print(f"الرقم الحقيقي / True Label: {true_label}")
    print(f"الرقم المتوقع / Predicted Label: {predicted_label}")
    print(f"الثقة / Confidence: {confidence:.2f}%")
    print(f"النتيجة / Result: {'✅ صحيح / Correct' if predicted_label == true_label else '❌ خاطئ / Incorrect'}")
    print("\n📊 الاحتماليات / Probabilities:")
    print("-" * 60)
    
    # ترتيب حسب الاحتمالية / Sort by probability
    sorted_indices = np.argsort(prediction[0])[::-1]
    for i in sorted_indices[:5]:  # أعلى 5 / Top 5
        prob = prediction[0][i] * 100
        bar = '█' * int(prob / 5)
        print(f"   الرقم {i} / Digit {i}: {bar} {prob:.2f}%")
    
    print("=" * 60)

# اختبار 3 عينات عشوائية / Test 3 random samples
for i in range(3):
    print(f"\n🎯 العينة {i+1}/3 / Sample {i+1}/3")
    test_random_sample()

# ═══════════════════════════════════════════════════════════════════════
# القسم 14: حفظ النموذج
# Section 14: Save Model
# ═══════════════════════════════════════════════════════════════════════

print("\n💾 حفظ النموذج...")
print("💾 Saving model...")

# حفظ النموذج الكامل / Save complete model
model.save('mnist_mlp_model.h5')
print("   ✅ تم حفظ النموذج في: mnist_mlp_model.h5")
print("   ✅ Model saved to: mnist_mlp_model.h5")

# حفظ الأوزان فقط / Save weights only
model.save_weights('mnist_mlp_weights.h5')
print("   ✅ تم حفظ الأوزان في: mnist_mlp_weights.h5")
print("   ✅ Weights saved to: mnist_mlp_weights.h5")

# حفظ معلومات النموذج / Save model info
model_info = {
    'architecture': 'MLP',
    'layers': [784, 128, 64, 10],
    'test_accuracy': float(test_acc),
    'test_loss': float(test_loss),
    'cv_mean_accuracy': float(mean_cv_score),
    'cv_std_accuracy': float(std_cv_score),
    'total_parameters': int(total_params)
}

import json
with open('model_info.json', 'w', encoding='utf-8') as f:
    json.dump(model_info, f, indent=4, ensure_ascii=False)

print("   ✅ تم حفظ معلومات النموذج في: model_info.json")
print("   ✅ Model info saved to: model_info.json")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 15: مثال على تحميل النموذج
# Section 15: Example of Loading Model
# ═══════════════════════════════════════════════════════════════════════

print("\n📥 مثال على تحميل النموذج...")
print("📥 Example of loading model...")

from tensorflow.keras.models import load_model

# تحميل النموذج / Load model
loaded_model = load_model('mnist_mlp_model.h5')
print("   ✅ تم تحميل النموذج بنجاح!")
print("   ✅ Model loaded successfully!")

# اختبار النموذج المحمل / Test loaded model
test_loss_loaded, test_acc_loaded = loaded_model.evaluate(X_test, y_test, verbose=0)
print(f"   ✅ دقة النموذج المحمل / Loaded Model Accuracy: {test_acc_loaded*100:.2f}%")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 16: تقرير نهائي شامل
# Section 16: Comprehensive Final Report
# ═══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("📄 التقرير النهائي / Final Report")
print("=" * 60)

report = f"""
╔══════════════════════════════════════════════════════════════╗
║           تقرير المشروع / Project Report                    ║
╚══════════════════════════════════════════════════════════════╝

📊 معلومات البيانات / Data Information:
   • مجموعة البيانات / Dataset: MNIST
   • صور التدريب / Training images: {len(X_train):,}
   • صور الاختبار / Test images: {len(X_test):,}
   • حجم كل صورة / Image size: 28×28 بكسل / pixels
   • عدد الفئات / Number of classes: 10 (0-9)

🏗️ معمارية النموذج / Model Architecture:
   • النوع / Type: Multi-Layer Perceptron (MLP)
   • الطبقات / Layers:
     - طبقة الإدخال / Input: 784 عصبون / neurons
     - طبقة مخفية 1 / Hidden 1: 128 عصبون / neurons (ReLU)
     - طبقة مخفية 2 / Hidden 2: 64 عصبون / neurons (ReLU)
     - طبقة المخرجات / Output: 10 أعصاب / neurons (Softmax)
   • إجمالي المعاملات / Total parameters: {total_params:,}

⚙️ إعدادات التدريب / Training Settings:
   • المحسن / Optimizer: Adam
   • دالة الخسارة / Loss: Categorical Cross-Entropy
   • عدد الـEpochs / Epochs: {len(history.history['accuracy'])}
   • حجم الدفعة / Batch size: 32
   • نسبة التحقق / Validation split: 20%

📈 النتائج / Results:
   • دقة التدريب / Training Accuracy: {final_train_acc*100:.2f}%
   • دقة التحقق / Validation Accuracy: {final_val_acc*100:.2f}%
   • دقة الاختبار / Test Accuracy: {test_acc*100:.2f}%
   • خسارة الاختبار / Test Loss: {test_loss:.4f}

🔄 التحقق المتقاطع / Cross-Validation (5-Fold):
   • متوسط الدقة / Mean Accuracy: {mean_cv_score*100:.2f}%
   • الانحراف المعياري / Std Deviation: ±{std_cv_score*100:.2f}%
   • أعلى دقة / Best: {np.max(cv_scores)*100:.2f}%
   • أدنى دقة / Worst: {np.min(cv_scores)*100:.2f}%

✅ الأداء / Performance:
   • الصور الصحيحة / Correct: {len(X_test) - len(errors):,} / {len(X_test):,}
   • الصور الخاطئة / Incorrect: {len(errors):,} / {len(X_test):,}
   • معدل الخطأ / Error Rate: {len(errors)/len(X_test)*100:.2f}%

💾 الملفات المحفوظة / Saved Files:
   ✓ mnist_mlp_model.h5 (النموذج الكامل / Complete model)
   ✓ mnist_mlp_weights.h5 (الأوزان / Weights)
   ✓ model_info.json (معلومات النموذج / Model info)
   ✓ training_history.png (منحنيات التدريب / Training curves)
   ✓ confusion_matrix.png (مصفوفة الارتباك / Confusion matrix)
   ✓ cross_validation_results.png (نتائج CV / CV results)

🎯 الخلاصة / Conclusion:
   النموذج يحقق دقة ممتازة (~{test_acc*100:.1f}%) على بيانات MNIST
   مما يثبت فعالية الشبكات العصبية في تصنيف الصور.
   
   The model achieves excellent accuracy (~{test_acc*100:.1f}%) on MNIST data,
   demonstrating the effectiveness of neural networks for image classification.

╔══════════════════════════════════════════════════════════════╗
║    تم إكمال المشروع بنجاح! / Project Completed Successfully! ║
╚══════════════════════════════════════════════════════════════╝
"""

print(report)

# حفظ التقرير / Save report
with open('final_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("✅ تم حفظ التقرير في: final_report.txt")
print("✅ Report saved to: final_report.txt")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# القسم 17: نصائح وتحسينات مستقبلية
# Section 17: Tips and Future Improvements
# ═══════════════════════════════════════════════════════════════════════

print("\n💡 نصائح للتحسين / Tips for Improvement:")
print("=" * 60)

tips = """
1. 🔧 استخدم CNN بدلاً من MLP:
   Use CNN instead of MLP:
   - دقة أعلى (>99%) / Higher accuracy (>99%)
   - أفضل للصور / Better for images
   - يتعلم الأنماط المكانية / Learns spatial patterns

2. 📊 Data Augmentation:
   - تدوير الصور / Rotate images
   - إزاحة / Shift
   - تكبير/تصغير / Zoom

3. 🎛️ Hyperparameter Tuning:
   - جرب أحجام طبقات مختلفة / Try different layer sizes
   - غير معدل التعلم / Change learning rate
   - اختبر batch sizes مختلفة / Test different batch sizes

4. 🔄 Ensemble Methods:
   - دمج عدة نماذج / Combine multiple models
   - تصويت أو متوسط / Voting or averaging
   - دقة أعلى / Higher accuracy

5. 🚀 نشر النموذج / Deploy the Model:
   - تطبيق ويب مع Flask / Web app with Flask
   - تطبيق موبايل مع TensorFlow Lite / Mobile with TF Lite
   - API للاستخدام / API for integration
"""

print(tips)
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════
# نهاية الكود / End of Code
# ═══════════════════════════════════════════════════════════════════════

print("\n🎉 انتهى المشروع بنجاح!")
print("🎉 Project completed successfully!")
print("\n" + "=" * 60)
print("شكراً لك! / Thank you!")
print("=" * 60)

"""
ملاحظات ختامية / Final Notes:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ الكود كامل وقابل للتشغيل مباشرة
✅ Code is complete and ready to run

✅ جميع الأقسام موثقة بالعربية والإنجليزية
✅ All sections documented in Arabic and English

✅ النماذج محفوظة ويمكن إعادة استخدامها
✅ Models saved and can be reused

✅ التقارير والرسوم البيانية جاهزة
✅ Reports and plots ready

📝 للاستخدام / To Use:
   1. شغل الكود من البداية للنهاية / Run code from start to finish
   2. انتظر انتهاء التدريب / Wait for training to complete
   3. راجع النتائج والرسوم / Review results and plots
   4. استخدم النموذج المحفوظ / Use the saved model

🎓 للتعلم / To Learn:
   - اقرأ التعليقات بعناية / Read comments carefully
   - جرب تغيير المعاملات / Try changing parameters
   - راقب كيف تتغير النتائج / Observe how results change
   - اسأل إذا لم تفهم شيئاً / Ask if something is unclear

🚀 للتطوير / To Develop:
   - أضف طبقات جديدة / Add new layers
   - جرب بيانات مختلفة / Try different data
   - ابني تطبيق عملي / Build a practical application
   - شارك مشروعك / Share your project

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
بالتوفيق! / Good Luck!
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
