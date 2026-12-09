import argparse
from pathlib import Path
import nibabel as nib
import numpy as np


def normalize_to_uint8(img_data, lower_pct=1.0, upper_pct=99.5):
    """Normaliza a intensidade da RM para [0, 255] com corte de outliers."""
    img = img_data.astype(np.float32)
    # Calcula percentis apenas nos voxels não-zerados (ou no volume todo se tudo for > 0)
    non_zero = img[img > 0]
    if non_zero.size > 0:
        vmin, vmax = np.percentile(non_zero, [lower_pct, upper_pct])
    else:
        vmin, vmax = float(img.min()), float(img.max())

    if vmax <= vmin:
        return np.zeros(img.shape, dtype=np.uint8)

    norm = np.clip((img - vmin) / (vmax - vmin), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def create_rgba_overlay_nifti(
    image_path,
    output_path,
    endo_color=(255, 50, 50),    # Vermelho para endocárdio
    epi_color=(50, 255, 100),     # Verde para epicárdio
    contour_alpha=0.75,           # Opacidade do contorno (0.0 = invisível, 1.0 = sólido)
    base_alpha=255,               # Opacidade do fundo em escala de cinza (0 a 255)
):
    image_path = Path(image_path)
    patient_id = image_path.name.removesuffix(".nii.gz").removesuffix(".nii")
    seg_dir = image_path.parent / "segmentations" / patient_id

    endo_path = seg_dir / f"{patient_id}_endocardium_mask.nii.gz"
    epi_path = seg_dir / f"{patient_id}_epicardium_mask.nii.gz"

    if not image_path.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")
    if not endo_path.is_file() or not epi_path.is_file():
        raise FileNotFoundError(
            f"Máscaras de contorno não encontradas em {seg_dir}. "
            "Verifique se o script de exportação foi rodado sem --only-labels."
        )

    # 1. Carrega imagem e máscaras de contorno
    img_nii = nib.load(str(image_path))
    img_data = np.asanyarray(img_nii.dataobj)
    endo_mask = np.asanyarray(nib.load(str(endo_path)).dataobj) > 0
    epi_mask = np.asanyarray(nib.load(str(epi_path)).dataobj) > 0

    if img_data.shape != endo_mask.shape or img_data.shape != epi_mask.shape:
        raise ValueError(
            f"Shapes incompatíveis: img={img_data.shape}, endo={endo_mask.shape}, epi={epi_mask.shape}"
        )

    # 2. Cria base em escala de cinza [0..255] como float32 para blending
    gray = normalize_to_uint8(img_data).astype(np.float32)
    r = gray.copy()
    g = gray.copy()
    b = gray.copy()
    a = np.full(img_data.shape, base_alpha, dtype=np.uint8)

    # 3. Aplica Alpha Blending dos contornos sobre a imagem base
    # Epicárdio primeiro
    r[epi_mask] = (1.0 - contour_alpha) * r[epi_mask] + contour_alpha * epi_color[0]
    g[epi_mask] = (1.0 - contour_alpha) * g[epi_mask] + contour_alpha * epi_color[1]
    b[epi_mask] = (1.0 - contour_alpha) * b[epi_mask] + contour_alpha * epi_color[2]
    a[epi_mask] = 255

    # Endocárdio por cima (caso haja sobreposição de 1 pixel em paredes muito finas)
    r[endo_mask] = (1.0 - contour_alpha) * r[endo_mask] + contour_alpha * endo_color[0]
    g[endo_mask] = (1.0 - contour_alpha) * g[endo_mask] + contour_alpha * endo_color[1]
    b[endo_mask] = (1.0 - contour_alpha) * b[endo_mask] + contour_alpha * endo_color[2]
    a[endo_mask] = 255

    # 4. Empacota como dtype estruturado RGBA nativo do padrão NIfTI-1
    # Isso mantém o shape exato (W, H, Z, T) sem adicionar uma 5ª dimensão!
    rgba_dtype = np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1"), ("A", "u1")])
    rgba_volume = np.empty(img_data.shape, dtype=rgba_dtype)
    rgba_volume["R"] = np.clip(r, 0, 255).astype(np.uint8)
    rgba_volume["G"] = np.clip(g, 0, 255).astype(np.uint8)
    rgba_volume["B"] = np.clip(b, 0, 255).astype(np.uint8)
    rgba_volume["A"] = a

    # 5. Cria o NIfTI preservando affine e cabeçalho espacial originais
    header = img_nii.header.copy()
    header.set_data_dtype(rgba_dtype)
    header.set_slope_inter(1.0, 0.0)

    out_nii = nib.Nifti1Image(rgba_volume, img_nii.affine, header)
    out_nii.set_qform(img_nii.get_qform(), int(img_nii.header["qform_code"]))
    out_nii.set_sform(img_nii.get_sform(), int(img_nii.header["sform_code"]))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_nii, str(output_path))
    print(f"Arquivo RGBA salvo com sucesso: {output_path}")
    print(f"Shape mantido: {out_nii.shape} | Dtype NIfTI: {out_nii.get_data_dtype()}")


def main():
    parser = argparse.ArgumentParser(
        description="Gera um único NIfTI RGBA (4D) combinando a RM e os contornos com transparência."
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Caminho para a imagem do paciente (ex: ../Datasets/Incor/Training/Hipertrófico/P103.nii.gz)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho de saída do .nii.gz colorido (padrão: salva na mesma pasta como PXXX_overlay_rgba.nii.gz)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.75,
        help="Transparência/opacidade dos contornos entre 0.0 e 1.0 (padrão: 0.75)",
    )
    args = parser.parse_args()

    if args.output is None:
        pid = args.image.name.removesuffix(".nii.gz").removesuffix(".nii")
        args.output = args.image.parent / f"{pid}_overlay_rgba.nii.gz"

    create_rgba_overlay_nifti(
        image_path=args.image,
        output_path=args.output,
        contour_alpha=args.alpha,
    )


if __name__ == "__main__":
    main()