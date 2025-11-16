"""
Test script for KOL Analyzer package
Run this after building the package to verify it works correctly
"""

import sys
import time

def test_import():
    """Test if package can be imported"""
    print("=" * 60)
    print("TEST 1: Import Package")
    print("=" * 60)
    
    try:
        from kol_analyzer import KOLAnalyzer
        print("✅ Package imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        print("\n💡 Solution: Install package first")
        print("   pip install dist/kol_analyzer-1.0.0-py3-none-any.whl")
        return False

def test_initialization():
    """Test if analyzer can be initialized"""
    print("\n" + "=" * 60)
    print("TEST 2: Initialize Analyzer")
    print("=" * 60)
    
    try:
        from kol_analyzer import KOLAnalyzer
        
        print("Loading models... (this may take a few seconds)")
        start = time.time()
        analyzer = KOLAnalyzer(verbose=True)
        elapsed = time.time() - start
        
        print(f"✅ Analyzer initialized in {elapsed:.2f}s")
        return analyzer
    except Exception as e:
        print(f"❌ Initialization failed: {e}")
        return None

def test_single_analysis(analyzer):
    """Test single text analysis"""
    print("\n" + "=" * 60)
    print("TEST 3: Single Text Analysis")
    print("=" * 60)
    
    test_text = "Elon Musk is amazing! His content is always engaging and professional."
    
    print(f"Input: {test_text}")
    print("\nAnalyzing...")
    
    try:
        start = time.time()
        result = analyzer.analyze(test_text)
        elapsed = time.time() - start
        
        print(f"✅ Analysis completed in {elapsed*1000:.0f}ms")
        print("\n📊 Results:")
        print("-" * 60)
        
        # KOLs detected
        print(f"\n🎯 KOLs Detected: {len(result['kols'])}")
        for kol in result['kols']:
            print(f"  - {kol['kol_name']} (confidence: {kol['confidence']:.2%}, method: {kol['method']})")
        
        # Aspects
        print(f"\n💭 Aspect Analysis:")
        for aspect, data in result['aspects'].items():
            sentiment = data['prediction']
            confidence = data['confidence']
            emoji = "😊" if sentiment == "Positive" else "😐" if sentiment == "Neutral" else "😞"
            print(f"  {emoji} {aspect:20s}: {sentiment:8s} ({confidence:.2%})")
        
        return result
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_batch_analysis(analyzer):
    """Test batch analysis"""
    print("\n" + "=" * 60)
    print("TEST 4: Batch Analysis")
    print("=" * 60)
    
    test_texts = [
        "Taylor Swift released a new album. It's incredible!",
        "Cristiano Ronaldo scored again! What a legend.",
        "Bill Gates talks about climate change. Very informative."
    ]
    
    print(f"Processing {len(test_texts)} texts...")
    
    try:
        start = time.time()
        results = analyzer.analyze_batch(test_texts)
        elapsed = time.time() - start
        
        print(f"✅ Batch analysis completed in {elapsed:.2f}s")
        print(f"   Average: {elapsed/len(test_texts)*1000:.0f}ms per text")
        
        print("\n📊 Summary:")
        print("-" * 60)
        
        for i, result in enumerate(results, 1):
            kols = [k['kol_name'] for k in result['kols']]
            positive_aspects = [asp for asp, data in result['aspects'].items() 
                              if data['prediction'] == 'Positive']
            
            print(f"\n{i}. Text: {result['text'][:50]}...")
            print(f"   KOLs: {', '.join(kols) if kols else 'None'}")
            print(f"   Positive aspects: {', '.join(positive_aspects[:3])}")
        
        return results
    except Exception as e:
        print(f"❌ Batch analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_model_info(analyzer):
    """Test model info retrieval"""
    print("\n" + "=" * 60)
    print("TEST 5: Model Information")
    print("=" * 60)
    
    try:
        info = analyzer.get_model_info()
        
        print("✅ Model info retrieved")
        print("\n📋 Details:")
        print(f"  Package version: {info['version']}")
        print(f"  Device: {info['device']}")
        print(f"  Number of KOLs: {info['num_kols']}")
        print(f"  Aspects: {', '.join(info['aspects'])}")
        
        return info
    except Exception as e:
        print(f"❌ Failed to get model info: {e}")
        return None

def main():
    print("\n🚀 KOL Analyzer Package Test Suite")
    print("=" * 60)
    
    # Test 1: Import
    if not test_import():
        sys.exit(1)
    
    # Test 2: Initialize
    analyzer = test_initialization()
    if analyzer is None:
        sys.exit(1)
    
    # Test 3: Single analysis
    single_result = test_single_analysis(analyzer)
    if single_result is None:
        sys.exit(1)
    
    # Test 4: Batch analysis
    batch_results = test_batch_analysis(analyzer)
    if batch_results is None:
        sys.exit(1)
    
    # Test 5: Model info
    model_info = test_model_info(analyzer)
    if model_info is None:
        sys.exit(1)
    
    # Final summary
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED!")
    print("=" * 60)
    print("\n✅ Package is ready for distribution")
    print("\n📦 Next steps:")
    print("   1. Share the .whl file with Airflow team")
    print("   2. Share AIRFLOW_INTEGRATION_GUIDE.md")
    print("   3. They install: pip install kol_analyzer-1.0.0-py3-none-any.whl")
    print("   4. They download spacy: python -m spacy download en_core_web_trf")
    print("   5. They use: from kol_analyzer import KOLAnalyzer")
    print("\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
