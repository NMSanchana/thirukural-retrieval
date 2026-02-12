"""
Diagnostic script to check Thirukural dataset structure
"""

print("=" * 70)
print("THIRUKURAL DATASET DIAGNOSTIC")
print("=" * 70)

# Test dataset loading
try:
    from datasets import load_dataset
    import pandas as pd
    
    print("\n✓ Loading dataset...")
    dataset = load_dataset("Selvakumarduraipandian/Thirukural", split="train")
    df = pd.DataFrame(dataset)
    
    print(f"✅ Dataset loaded successfully!")
    print(f"\n📊 Dataset Information:")
    print(f"  - Total records: {len(df)}")
    print(f"  - Total columns: {len(df.columns)}")
    
    print(f"\n📋 Column Names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col} (dtype: {df[col].dtype})")
    
    print(f"\n🔍 Sample Data (first 3 rows):")
    print(df.head(3).to_string())
    
    print(f"\n📝 Text Columns (object dtype):")
    text_cols = [col for col in df.columns if df[col].dtype == 'object']
    for col in text_cols:
        sample_text = str(df[col].iloc[0])[:50] if len(df) > 0 else "N/A"
        print(f"  - {col}: {sample_text}...")
    
    print(f"\n✅ Recommended columns for search:")
    if text_cols:
        print(f"  Primary: {text_cols[0]}")
        if len(text_cols) > 1:
            print(f"  Alternatives: {', '.join(text_cols[1:])}")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)