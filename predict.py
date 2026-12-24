"""Interactive upcycling pilot. Dimensions refer to a single usable rectangle."""
import argparse
import math

# Cut sizes in cm include a 1 cm allowance at each edge.
PROJECTS = {
    'Corduroy': ('Pocket patch', 14, 16, 'Align the ribs, turn the edges under and sew onto a bag.'),
    'Fleece': ('Dusting cloth', 20, 20, 'Round the corners and finish any shedding edges.'),
    'Mesh': ('Ventilated pocket', 18, 20, 'Bind the edges with tape and sew three sides onto a bag.'),
    'Chiffon': ('Decorative bow', 10, 32, 'Roll the raw edges, stitch them down and tie a bow.'),
    'Knitted': ('Stretch patch', 10, 10, 'Match the direction of stretch and attach with a zigzag stitch.'),
    'Terry Cloth': ('Washcloth', 22, 22, 'Bind the edges with cotton tape to prevent fraying.'),
    'Denim': ('Patch pocket', 14, 16, 'Fold the top twice by 1 cm. Turn the other edges under 1 cm and stitch onto a bag.'),
    'Lace': ('Decorative panel', 12, 12, 'Turn each edge under 1 cm and stitch onto a backing fabric.'),
    'Velvet': ('Jewellery mat', 18, 22, 'Turn the edges under 1 cm and sew to a matching lining, pile facing up.'),
    'Satin': ('Ribbon bookmark', 6, 24, 'Turn each edge under 1 cm, fold lengthwise and stitch closed.'),
}

def recommend(label, width, height):
    if not all(math.isfinite(n) and n > 0 for n in (width,height)):
        raise ValueError('Enter positive, finite dimensions in cm.')
    if label not in PROJECTS:
        return 'No fabric-specific suggestion. Save the piece for a scrap collage.'
    title,a,b,steps=PROJECTS[label]
    if not all(have>=need for have,need in zip(sorted((width,height)),sorted((a,b)))):
        return f'Insufficient fabric for {title.lower()} ({a} x {b} cm). Save for a scrap collage.'
    return f'{title} (cut {a} x {b} cm). {steps}'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('photo')
    args=parser.parse_args()
    from PIL import Image
    from fashionclip import image_vector
    from screening import ACTIVE, build, quality, rank
    try:
        warning=quality(args.photo)
        if warning:
            print(warning)
            return
        choices,warning=rank(image_vector(args.photo),ACTIVE,build(ACTIVE))
    except (OSError,Image.DecompressionBombError,ValueError) as exc:
        parser.error(f'Cannot read photo. Please retry with a valid image. {exc}')
    if warning:
        print(warning+'. Try another photo or identify the material manually.')
        choices=[]
    else:
        print('Closest visual matches (not fibre composition):')
        for n,choice in enumerate(choices,1):
            print(f'{n}. {choice}')
    print('Manual options:', ', '.join(PROJECTS))
    answer=input('Choose a displayed number or type a fabric name. Enter skips: ').strip().title()
    label=dict(enumerate(choices,1)).get(int(answer), '') if answer in ('1','2','3') else answer
    if label not in PROJECTS:
        print('Skipping fabric-specific advice.')
        return
    if input('Is there an intact, clean area you can cut out? [y/N] ').lower() not in ('y','yes'):
        print('Set aside for repair or cleaning before cutting.')
        return
    try:
        w,h=map(float,input('Usable rectangle width and height in cm, e.g. 20 30: ').split())
        print(recommend(label,w,h))
    except ValueError:
        parser.error('Enter two positive numbers in cm.')

if __name__=='__main__':
    main()
