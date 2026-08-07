

# [NeurIPS'24] Aprendizaje Continuo por Contraste para Reconocimiento Semi-supervisado de Cola Larga

<!-- Esta es la implementación en PyTorch de AprendizAprendizaje Continuo por Contraste para Reconocimiento Semi-supervisado de Cola Larga. -->
Esta es la implementación en PyTorch de [Continuous Contrastive Learning for Long-Tailed Semi-Supervised Recognition] en NeurIPS 2024.
## Resumen
El aprendizaje semi-supervisado de cola larga es una tarea desafiante que tiene como objetivo entrenar un modelo utilizando datos etiquetados limitados que presentan una distribución de etiquetas de cola larga. Los métodos más avanzados en LTSSL dependen de pseudoetiquetas de alta calidad asignadas a grandes cantidades de datos no etiquetados. Sin embargo, la mayoría de ellos pasan por alto el efecto de las representaciones aprendidas por la red y suelen ser menos efectivos al manejar datos no etiquetados del mundo real, los cuales generalmente siguen una distribución distinta en comparación con los datos etiquetados. En este artículo, presentamos un marco probabilístico que unifica varias propuestas recientes para abordar problemas de aprendizaje de cola larga. Nuestro marco deduce la pérdida de contraste supervisado balanceada por clase al utilizar la estimación de densidad kernel gaussiana, y se generaliza a datos no etiquetados basándose en pseudoetiquetas continuas, confiables y suavizadas. Estimamos progresivamente la distribución subyacente y optimizamos su alineación con las predicciones del modelo para abordar la distribución desconocida de los datos no etiquetados en el mundo real. Experimentos extensos en varios conjuntos de datos con distribuciones variables de datos no etiquetados muestran la ventaja de nuestra propuesta sobre los métodos de vanguardia anteriores, p. ej., mejoras superiores al 4 % en ImageNet-127. El código fuente está disponible en el material complementario.

## Método

<p align = "center">
<img src="assets/model.png" width="90%" />
</p>

## Requisitos

- Python 3.7.13
- PyTorch 1.12.0+cu116
- torchvision
- numpy
- progress



## Datos

La estructura de directorios para los conjuntos de datos se ve así:
```
datasets
├── cifar-10
├── cifar-100
├── stl-10
├── imagenet32
└── imagenet64
```

## Hardware
La mayoría de los experimentos se pueden reproducir utilizando una sola GPU con 24 GB de memoria (conjuntos de datos más grandes como imagenet64 requieren el uso de paralelismo multi-GPU).

## Uso
Para entrenar el método propuesto en diferentes configuraciones, ejecute
```
python train.py --dataset [data] --num-max [N1] --num-max-u [N2] --arch [model] --imb-ratio-label [3] --imb-ratio-unlabel [N4] --flag-reverse-LT [B1]
```
La variable `[data]` puede ser el nombre del conjunto de datos, incluyendo 'cifar10', 'cifar100', 'stl10', 'smallimagenet', etc.

La variable `[model]` puede ser el nombre de la red principal (backbone), incluyendo 'wideresnet', 'resnet', etc.

`[N1]`, `[N2]` denotan el número máximo de datos etiquetados y no etiquetados respectivamente. Deben ser enteros mayores que 0.

`[N3]`, `[N4]` denotan la proporción de desequilibrio de los datos etiquetados y no etiquetados. Deben ser enteros mayores que 1.

`[B1]` denota si se debe revertir la distribución de los datos no etiquetados. Su valor debe ser una variable lógica.



## Ejemplos de Uso

Por ejemplo, para entrenar nuestro CCL propuesto en CIFAR100-LT con diferentes configuraciones:

Para consistente:

```
python train.py --dataset cifar100 --num-max 50 --num-max-u 400 --arch wideresnet --batch-size 64 --lr 0.03  --imb-ratio-label 10 --imb-ratio-unlabel 10  --out out/cifar-100/N50_M400/consistent_10
```

Para uniforme:

```
python train.py --dataset cifar100 --num-max 50 --num-max-u 400 --arch wideresnet --batch-size 64 --lr 0.03 --imb-ratio-label 10 --imb-ratio-unlabel 1 --out out/cifar-100/N50_M400/uniform_10  
```

Para invertida:

```
python train.py --dataset cifar100 --num-max 50 --num-max-u 400 --arch wideresnet --batch-size 64 --lr 0.03  --imb-ratio-label 10 --imb-ratio-unlabel 10  --flag-reverse-LT 1 --out out/cifar-100/N50_M400/reversed_10
```
Se pueden encontrar más comandos para ejecutar otras configuraciones en el archivo de configuración. 

## Agradecimientos
Nuestro código de CCL se basa en la implementación de FixMatch. Agradecemos a los autores de [FixMatch](https://github.com/kekmodel/FixMatch-pytorch) por hacer su código público.

## Cita
Si encuentra este código útil para su investigación, considere citar nuestro trabajo:
```bibtex
@inproceedings{zhou2024CCL,
  title={Continuous Contrastive Learning for Long-Tailed Semi-Supervised Recognition},
  author={Zi-Hao Zhou and Si-Yuan Fang and Zi-Jing Zhou and Tong-Wei and Yuan-Yu Wan and Min-Ling Zhang},
  booktitle={Advances in Neural Information Processing Systems 37},
  year={2024}
}
```
