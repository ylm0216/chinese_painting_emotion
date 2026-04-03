# CPED-7 Dataset

Chinese Painting Emotion Dataset with 7 emotion categories.

## Sample Dataset (Included)

This directory contains sample images of **traditional Chinese paintings** (ink on paper/silk) from public domain sources for code demonstration and testing:

- **Source**: Metropolitan Museum of Art (Open Access)
- **License**: Public domain
- **Content**: Authentic traditional Chinese paintings (scrolls, album leaves, etc.)
- **Purpose**: Code testing and validation

**Note**: These are real traditional Chinese paintings (ink/color on paper or silk), matching the data characteristics described in the manuscript.

### Distribution

```
Total: 100 images (real Chinese paintings)

Train (66 images):
  - Tranquility: 9 images
  - Melancholy: 10 images
  - Vigor: 9 images
  - Elegance: 10 images
  - Desolation: 8 images
  - Joy: 10 images
  - Solemnity: 10 images

Validation (21 images):
  - Each category: 3 images

Test (13 images):
  - Each category: 2 images (Desolation: 1)
```

## Full Dataset

The complete CPED-7 dataset contains **7,842 images** with the following distribution:

| Category | Images | Percentage |
|----------|--------|------------|
| Tranquility | 2,145 | 27.4% |
| Melancholy | 1,234 | 15.7% |
| Vigor | 987 | 12.6% |
| Elegance | 1,456 | 18.6% |
| Desolation | 756 | 9.6% |
| Joy | 892 | 11.4% |
| Solemnity | 372 | 4.7% |

### Accessing the Full Dataset

The full dataset is available upon request for academic research purposes.

**To request access:**

1. Contact the authors (see main README)
2. Provide institutional affiliation and research purpose
3. Agree to dataset usage terms

**Why request-based access?**

- Dataset requires expert annotation by art historians
- Ensures proper academic use and citation
- Maintains data quality and integrity
- Standard practice in academic research

## Dataset Structure

```
CPED-7/
├── train/
│   ├── tranquility/
│   ├── melancholy/
│   ├── vigor/
│   ├── elegance/
│   ├── desolation/
│   ├── joy/
│   └── solemnity/
├── val/
│   └── [same structure]
├── test/
│   └── [same structure]
└── dataset_info.json
```

## Image Specifications

- **Format**: JPG
- **Resolution**: Variable (resized to 448×448 during training)
- **Content**: Traditional Chinese paintings (Tang-Qing dynasties)
- **Quality**: Museum-grade digital reproductions

## Emotion Categories

### Tranquility (宁静)
Peaceful landscapes, serene water scenes, minimal composition

### Melancholy (忧郁)
Autumn scenes, solitary figures, subdued colors

### Vigor (活力)
Dynamic compositions, bold brushwork, energetic subjects

### Elegance (优雅)
Refined compositions, delicate details, graceful elements

### Desolation (荒凉)
Barren landscapes, minimal elements, vast empty spaces

### Joy (喜悦)
Festive scenes, bright colors, lively atmosphere

### Solemnity (庄重)
Formal portraits, ceremonial scenes, dignified subjects

## Alternative Data Sources

For development and testing, you can collect additional images from:

1. **National Palace Museum** (Taiwan)
   - URL: https://www.npm.gov.tw/
   - 70,000+ high-resolution images
   - Open data policy

2. **Metropolitan Museum of Art**
   - URL: https://www.metmuseum.org/art/collection
   - Open Access collection
   - Public domain images

3. **GitHub Datasets**
   - Chinese Painting Dataset: https://github.com/ychen93/Chinese-Painting-Dataset
   - Landscape Dataset: https://github.com/alicex2020/Chinese-Landscape-Painting-Dataset

See `../DATA_COLLECTION_GUIDE.md` for detailed instructions.

## Citation

When using this dataset, please cite:

```
[Citation will be added upon publication]
```

## License

- **Sample images (74)**: Public domain (Met Museum Open Access)
- **Full dataset (7,842)**: Available upon request, subject to usage agreement

## Contact

For full dataset access requests:
- Email: auha368@163.com
- Include: Affiliation, research purpose, intended use
