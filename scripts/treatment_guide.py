def treatment_recommendations():
    print("💊 LUNG CANCER TREATMENT GUIDELINES")
    print("=" * 60)
    
    treatment_guidelines = {
        'adenocarcinoma': {
            'first_line': [
                'Surgical resection for early stage',
                'EGFR testing for targeted therapy',
                'Chemotherapy: Pemetrexed + Platinum'
            ],
            'targeted_therapies': [
                'Osimertinib (EGFR mutations)',
                'Alectinib (ALK rearrangements)',
                'Dabrafenib + Trametinib (BRAF mutations)'
            ],
            'immunotherapy': [
                'Pembrolizumab (PD-L1 ≥50%)',
                'Atezolizumab + Chemotherapy'
            ],
            'side_effects': [
                'Fatigue, nausea, hair loss (chemotherapy)',
                'Rash, diarrhea (targeted therapy)',
                'Pneumonitis, thyroid issues (immunotherapy)'
            ]
        },
        
        'large.cell.carcinoma': {
            'first_line': [
                'Chemotherapy: Etoposide + Platinum',
                'Radiation therapy',
                'Immunotherapy combination'
            ],
            'specific_drugs': [
                'Carboplatin + Etoposide',
                'Cisplatin + Etoposide',
                'Atezolizumab maintenance'
            ],
            'palliative_care': [
                'Pain management: Opioids',
                'Oxygen therapy for dyspnea',
                'Nutritional support'
            ]
        },
        
        'squamous.cell.carcinoma': {
            'first_line': [
                'Surgical resection if possible',
                'Chemoradiation for locally advanced',
                'Immunotherapy for metastatic'
            ],
            'specific_drugs': [
                'Cisplatin + Gemcitabine',
                'Nivolumab (second line)',
                'Pembrolizumab (PD-L1 positive)'
            ]
        }
    }
    
    for cancer_type, treatments in treatment_guidelines.items():
        print(f"\n🎯 {cancer_type.upper()} - TREATMENT PROTOCOLS:")
        print(f"   💊 First-line Treatments:")
        for treatment in treatments['first_line']:
            print(f"      • {treatment}")
        
        if 'targeted_therapies' in treatments:
            print(f"   🎯 Targeted Therapies:")
            for therapy in treatments['targeted_therapies']:
                print(f"      • {therapy}")
        
        if 'side_effects' in treatments:
            print(f"   ⚠️  Common Side Effects:")
            for effect in treatments['side_effects']:
                print(f"      • {effect}")

if __name__ == "__main__":
    treatment_recommendations()