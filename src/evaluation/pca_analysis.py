
import numpy as np
import pandas as pd

from sklearn.metrics import silhouette_score


def reference_overlap_in_projection(Z, labels):
    """
    Avalia a separação dos rótulos de referência em uma projeção.

    Os rótulos são utilizados somente para avaliação,
    nunca para ajustar o PCA.
    """
    labels = np.asarray(labels)

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        raise ValueError(
            "São necessárias pelo menos duas classes e "
            "mais amostras do que classes."
        )

    silhouette = silhouette_score(Z, labels)

    overall_mean = np.mean(Z, axis=0)

    total_variance = np.sum(
        (Z - overall_mean) ** 2
    )

    between_variance = 0.0

    for label in unique_labels:
        group = Z[labels == label]
        group_mean = np.mean(group, axis=0)

        between_variance += (
            len(group) * np.sum(
                (group_mean - overall_mean) ** 2
            )
        )

    fraction_between = (
        between_variance / total_variance
        if total_variance > 0 else np.nan
    )

    return {
        "silhouette_referencia": silhouette,
        "fracao_variancia_entre_classes": fraction_between
    }


def summarize_components(
    components,
    explained_variance_ratio,
    n_components=8,
    img_size=(32, 32)
):
    """
    Resume características espaciais e energéticas
    das componentes principais.
    """
    height, width = img_size

    summaries = []

    for i in range(n_components):

        image = components[i].reshape(
            height, width, 3
        )

        abs_image = np.abs(image)

        # Energia relativa por canal de cor
        channel_energy = np.sum(
            image ** 2, axis=(0, 1)
        )

        total_energy = channel_energy.sum()

        channel_percentages = (
            100 * channel_energy / total_energy
            if total_energy > 0
            else np.zeros(3)
        )

        # Região central da imagem
        center_mask = np.zeros(
            (height, width), dtype=bool
        )

        center_mask[
            height // 4: 3 * height // 4,
            width // 4: 3 * width // 4
        ] = True

        center_energy = abs_image[center_mask].mean()
        border_energy = abs_image[~center_mask].mean()

        center_border_ratio = (
            center_energy / border_energy
            if border_energy > 0 else np.nan
        )

        summaries.append({
            "componente": f"PC{i + 1}",
            "variancia_explicada (%)":
                explained_variance_ratio[i] * 100,
            "energia_R (%)": channel_percentages[0],
            "energia_G (%)": channel_percentages[1],
            "energia_B (%)": channel_percentages[2],
            "centro_borda": center_border_ratio
        })

    return pd.DataFrame(summaries)


def correlate_component_cues(
    scores,
    X_raw,
    img_size=(32, 32)
):
    """
    Correlaciona os scores das componentes com características
    visuais globais das imagens originais.
    """
    height, width = img_size

    images = X_raw.reshape(
        -1, height, width, 3
    )

    # Características visuais de cada imagem
    brightness = images.mean(axis=(1, 2, 3))

    left_right = (
        images[:, :, :width // 2, :].mean(axis=(1, 2, 3))
        -
        images[:, :, width // 2:, :].mean(axis=(1, 2, 3))
    )

    top_bottom = (
        images[:, :height // 2, :, :].mean(axis=(1, 2, 3))
        -
        images[:, height // 2:, :, :].mean(axis=(1, 2, 3))
    )

    blue_red = (
        images[:, :, :, 2].mean(axis=(1, 2))
        -
        images[:, :, :, 0].mean(axis=(1, 2))
    )

    cues = {
        "brilho_medio": brightness,
        "gradiente_esquerda_direita": left_right,
        "gradiente_cima_baixo": top_bottom,
        "azul_menos_vermelho": blue_red
    }

    results = []

    for i in range(scores.shape[1]):

        row = {"componente": f"PC{i + 1}"}

        for cue_name, cue_values in cues.items():

            if np.std(scores[:, i]) == 0 or np.std(cue_values) == 0:
                correlation = np.nan
            else:
                correlation = np.corrcoef(
                    scores[:, i],
                    cue_values
                )[0, 1]

            row[cue_name] = correlation

        results.append(row)

    return pd.DataFrame(results)
