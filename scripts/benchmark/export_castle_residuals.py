"""Residuos z-x e y-x de los modelos registrados en una comparacion multicheckpoint."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from evaluate import load_vnet
from ddr.data import add_poisson_noise, load_image, psnr
from ddr.poisson_methods import denoise_anscombe


def residual_gray(reference, reconstruction):
    # Promedio RGB firmado; los residuos RGB completos se conservan en NPZ.
    return (reference - reconstruction).mean(axis=0)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True, help="Carpeta con protocol.json")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, help="top left height width; por defecto el recorte del protocolo")
    parser.add_argument("--image-name", default="water_castle", help="Nombre de subcarpeta de la imagen")
    parser.add_argument("--output", type=Path, help="Carpeta de salida; por defecto la comparacion original")
    parser.add_argument("--limit", type=float, default=.1, help="Escala comun simetrica [-limit,+limit], unidades normalizadas")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not np.isfinite(args.limit) or args.limit <= 0:
        parser.error("--limit debe ser positivo y finito")
    protocol = json.loads((args.comparison/'protocol.json').read_text(encoding='utf-8'))
    clean = torch.from_numpy(load_image(args.image, channels=protocol.get('channels', 3)))[None]
    peak = protocol['castle_peak']
    noisy = add_poisson_noise(clean, peak, torch.Generator().manual_seed(protocol['seed']))
    crop = args.crop if args.crop is not None else protocol['crop']
    top,left,height,width = crop
    if min(top,left) < 0 or min(height,width) < 1 or top+height > clean.shape[-2] or left+width > clean.shape[-1]:
        parser.error('Recorte fuera de la imagen')
    region = (slice(None),slice(top,top+height),slice(left,left+width))
    if Path(args.image_name).name != args.image_name or args.image_name in ('.','..'):
        parser.error('--image-name debe ser un nombre simple de carpeta')
    image_dir = (args.output or args.comparison)/args.image_name/f'peak_{peak:g}'
    output = image_dir/'residuals'
    output.mkdir(parents=True,exist_ok=True)
    arrays = dict(y=clean[0].numpy(), z=noisy[0].numpy())
    labels, stats = [], []
    for index,record in enumerate(protocol['models']):
        method = record.get('method','pp')
        if method not in ('anscombe','pp','pl2'):
            raise ValueError(f'Metodo desconocido: {method}')
        model,config = load_vnet(Path(record['checkpoint']),args.device)
        if method == 'anscombe':
            restored = denoise_anscombe(noisy[0].permute(1,2,0).numpy(),peak,model,
                                        unbiased=True,sigma_ref=protocol.get('sigma_ref',25.))
            x = np.ascontiguousarray(restored.transpose(2,0,1))
        else:
            if method == 'pp' and config['D'].get('config',{}).get('peak_scaling','none') == 'none':
                model.lmbda.mul_(peak/protocol['train_peak'])
            z = noisy.to(args.device)
            x = model(z,z,peak=peak)[-1][0].cpu().numpy()
            del z
        if not np.isfinite(x).all():
            raise RuntimeError(f'Salida no finita: {record["label"]}')
        arrays[f'x_{index+1}'] = x
        labels.append(record['label'])
        print(f'Reconstruido: {record["label"]}',flush=True)
        del model
    # Exportar tambien los paneles y las filas de reconstruccion, sin repetir inferencias.
    panels = [('clean','Limpio',arrays['y'],None),
              ('noisy',f'Degradado (peak {peak:g})',arrays['z'],
               psnr(torch.from_numpy(arrays['z'][region])[None],torch.from_numpy(arrays['y'][region])[None]))]
    for index,label in enumerate(labels):
        x = arrays[f'x_{index+1}']
        score = psnr(torch.from_numpy(x[region])[None],torch.from_numpy(arrays['y'][region])[None])
        panels.append((f'model_{index+1}',label,x,score))
    for name,label,array,score in panels:
        pixels = np.rint(np.clip(array.transpose(1,2,0),0,1)*255).astype(np.uint8)
        image = Image.fromarray(pixels[..., 0] if pixels.shape[-1] == 1 else pixels)
        image.save(image_dir/f'{name}_full.png')
        image.crop((left,top,left+width,top+height)).save(image_dir/f'{name}_crop.png')
    groups = [(panels[:2],'reference_crop.png')]
    groups += [(panels[start:start+4], 'models_crop.png' if start==2 else f'models_{start}_crop.png') for start in range(2,len(panels),4)]
    for group,filename in groups:
        fig,axes = plt.subplots(1,len(group),figsize=(3*len(group),3.3),squeeze=False)
        for ax,(name,label,array,score) in zip(axes[0],group):
            pixels = np.clip(array[region].transpose(1,2,0),0,1)
            if pixels.shape[-1] == 1:
                ax.imshow(pixels[..., 0], cmap='gray', vmin=0, vmax=1)
            else:
                ax.imshow(pixels)
            ax.set_title(label,fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            if score is not None:
                ax.set_xlabel(f'{score:.2f} dB'.replace('.',','))
        fig.tight_layout(pad=.5,w_pad=.5)
        fig.savefig(image_dir/filename,dpi=180,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    for name,reference in (('z_minus_x',arrays['z']),('y_minus_x',arrays['y'])):
        # Maximo cuatro columnas por fila, conservando orden y escala comunes.
        for start in range(0,len(labels),4):
            selected = list(range(start,min(start+4,len(labels))))
            fig,axes = plt.subplots(1,len(selected),figsize=(3.5*len(selected)+.6,3.6),squeeze=False,layout='constrained')
            for ax,index in zip(axes[0],selected):
                residual = reference-arrays[f'x_{index+1}']
                arrays[f'{name}_{index+1}'] = residual
                gray = residual_gray(reference[region],arrays[f'x_{index+1}'][region])
                plotted = ax.imshow(gray,cmap='gray',vmin=-args.limit,vmax=args.limit,interpolation='nearest')
                ax.set_title(labels[index],fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
                stats.append(dict(residual=name,model=labels[index],mean=float(gray.mean()),
                                  rmse=float(np.sqrt(np.mean(gray**2))),
                                  saturated_fraction=float(np.mean(np.abs(gray)>args.limit))))
            fig.suptitle('z − x' if name=='z_minus_x' else 'y − x')
            suffix='' if start==0 else f'_{start//4+1}'
            fig.savefig(output/f'{name}_crop{suffix}.png',dpi=200,facecolor='white')
            plt.close(fig)
    np.savez_compressed(output/'residuals_float32.npz',**arrays)
    (output/'protocol.json').write_text(json.dumps(dict(
        source=str((args.comparison/'protocol.json').resolve()), image=str(args.image.resolve()),
        peak=peak,seed=protocol['seed'],crop=crop,labels=labels,
        display='signed channel mean; gray(0)=0.5',limit=args.limit,stats=stats,
        reconstruction='same inference protocol; Anscombe retains its existing final clip',
        npz='Full-image float arrays CHW: y,z,x_N,z_minus_x_N,y_minus_x_N'),indent=2),encoding='utf-8')
    print(f'Resultados: {output.resolve()}')


if __name__=='__main__':
    main()
