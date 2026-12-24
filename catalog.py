"""Cut dimensions are for one rectangle, including folds. Times are estimates."""
from predict import PROJECTS

# Each line holds a title, cut size, minutes, extra supplies and construction steps.
EXTRA = {
'Denim': [
('Key wristlet',6,32,25,'Split ring','Fold both long edges to the middle. Fold lengthwise again and stitch along both sides. Thread through the ring and overlap the ends by 3 cm. Sew a box through the overlap.'),
('Mug coaster',13,13,20,'Felt backing','Cut felt 11 cm square. Center it on the wrong side. Fold the denim edges over the felt by 1 cm. Stitch around the perimeter.'),
('Tool roll',42,38,65,'Tie ribbon','Hem all edges by 1 cm. Fold the bottom 14 cm up. Sew both sides and vertical channels to fit your tools. Attach ribbon at one side to tie the roll.'),
('Cable wrap',5,14,20,'Hook and loop tape','Fold in the raw edges and stitch them down. Sew one tab on each end on opposite faces. Wrap around a coiled cable and fasten.')],
'Lace': [
('Greeting card inset',6,9,10,'Blank card and craft glue','Lay the lace flat on the front of a folded card. Dab glue only under the dense parts of the pattern. Press under a book until dry.'),
('Sleeve trim',5,32,30,'Sleeve with a 28 cm cuff','Check the cuff fits the strip with overlap. Fold in the short ends. Pin along the cuff and stitch along the top border without restricting the opening.'),
('Hoop wall hanging',24,24,15,'18 cm embroidery hoop','Center the motif over the inner hoop. Tighten the outer hoop evenly. Trim excess and gather the back edge with running stitches.'),
('Journal overlay',16,22,25,'A5 notebook and fabric glue','Place the lace on the front cover. Trim it clear of the spine. Glue along the solid areas and allow to dry with the book open.')],
'Velvet': [
('Display pad',9,9,20,'6 cm square of foam and glue','Lay velvet face down. Center thin foam on top. Fold the corners in, then glue the edges to the back. Let dry before placing jewellery on it.'),
('Mini drawstring bag',16,34,45,'Two lengths of cord','Finish raw edges. Fold each short end over 2 cm and stitch a channel. Fold right sides together and sew sides below the channels. Turn and thread cords in opposite directions.'),
('Cushion stripe',12,44,30,'40 cm flat cushion panel','Align the pile with the panel. Turn long edges under by 1 cm. Center and stitch both sides. Trim ends flush before assembling the cushion.'),
('Ring roll',12,20,20,'Soft batting','Roll batting into a 10 cm cylinder. Wrap velvet around it with the pile outside. Tuck the ends in and slipstitch the seam. Place in a jewellery tray.')],
'Satin': [
('Gift ribbon',5,45,15,'Matching thread','Trim a straight strip. Double turn the long edges narrowly and stitch. Turn in the ends and tie around a small gift.'),
('Hair scrunchie',10,48,35,'18 cm elastic and safety pin','Fold lengthwise with right sides together. Stitch a tube with a 1 cm seam and turn it out. Thread elastic through and securely join its ends. Tuck one tube end inside the other and stitch.'),
('Flower pin',5,18,20,'Felt circle and brooch back','Fold the strip lengthwise. Gather the raw edge with running stitches. Coil it into a flower and secure to felt. Sew the brooch back onto the felt.'),
('Sleep pillow cover',34,80,55,'30 cm square cushion insert','Double hem both short edges by 1 cm twice. Fold the ends toward the center with right sides together to form a 30 cm square with overlap. Stitch side seams 2 cm in and turn through the overlap.')],
'Corduroy': [
('Zipper pull',4,14,15,'Small ring','Fold long edges inward and topstitch. Slip through the ring. Fold in half and stitch ends together. Clip the ring onto a zipper.'),
('Book sleeve',24,54,45,'Paperback up to 20 by 24 cm','Align ribs along the length. Double hem short ends and fold right sides together. Stitch long sides with 1 cm seams. Turn out and check the fit.'),
('Desk mat',32,42,40,'30 by 40 cm felt backing','Center felt on the reverse. Turn corduroy edges over the felt. Miter the corners and stitch around the border.'),
('Elbow patch',12,16,25,'Woven jacket','Round the corners and finish with zigzag stitching. Position over the worn area with the elbow slightly bent. Pin and sew around the edge.')],
'Fleece': [
('Pin cushion',10,20,20,'Stuffing','Fold the strip in half. Sew around the open sides leaving a turning gap. Turn, fill lightly and close with ladder stitch.'),
('Glasses pouch',12,38,25,'Matching thread','Bring short ends together with the soft side inward. Sew the long sides with a 1 cm allowance. Turn out and check that glasses slide in without pressure.'),
('Neck warmer',28,64,25,'Stretch thread','Check that the long direction stretches comfortably over the head. Sew the short ends together with a stretch stitch. Fold the raw rims inward and zigzag stitch.'),
('Chair leg pad',6,6,10,'Double-sided fabric tape','Trace the chair foot on the fleece. Cut just inside the outline. Tape to a clean, dry chair foot and check stability before use.')],
'Mesh': [
('Produce bag',30,60,45,'Cord and binding tape','Bind the side edges. Fold both short ends into 2 cm channels and stitch. Fold in half and join sides below the channels. Thread a cord through both channels.'),
('Earring display',16,21,15,'Empty 12 by 17 cm frame','Remove the glass. Stretch mesh over the back of the frame. Secure opposite edges evenly with fabric tape. Hook earrings through the mesh.'),
('Airy gift pouch',12,26,25,'Ribbon','Fold in half across the length. Bind the side seams. Finish the open rim and weave a ribbon through the mesh below it.'),
('Embroidery inset',8,8,20,'Heavy card and embroidery floss','Cut a 5 cm window in a card. Stitch a small design through the mesh. Tape the edges behind the window and cover with backing card.')],
'Chiffon': [
('Gift wrap square',40,40,30,'Fine thread','Roll and stitch narrow hems along all edges. Center a small box on the square. Knot opposite corners in pairs.'),
('Layered flower',8,24,25,'Felt backing','Divide into three squares. Round the corners and stack with edges offset. Pinch and stitch the centers together. Attach to a felt base.'),
('Floating scarf',24,110,45,'Fine thread','Square the ends on grain. Roll each long edge twice and stitch with a fine needle. Repeat along the short edges.'),
('Sheer card window',7,10,10,'Folded card and paper tape','Cut a window smaller than the chiffon in the front of the card. Tape the fabric behind it under light tension. Cover taped edges with paper strips.')],
'Knitted': [
('Soft headband',12,54,30,'Stretch thread','Check the long edge stretches around the head. Sew a long tube with a stretch stitch and turn. Tuck one end into the other and stitch the join.'),
('Hair tie strip',5,28,10,'Non-fraying jersey only','Cut along the stretch direction. Pull gently so the edges curl. Knot the ends to make a soft loop.'),
('Cup sleeve',11,28,25,'Straight-sided cold cup','Check the strip stretches around the cup. Fold the long edges inward and zigzag stitch. Join the short ends snugly and slide onto the cup.'),
('Soft phone sock',11,36,25,'Stretch needle','Fold across the middle. Sew both sides with a narrow stretch seam. Turn out and hem the opening without stretching it.')],
'Terry Cloth': [
('Reusable face pad',9,9,15,'Cotton backing','Cut a matching backing square. Place right sides together and sew leaving a small gap. Turn and topstitch to close. Wash before use.'),
('Hand towel',28,46,35,'Bias tape and hanging loop','Round the corners. Bind all edges with tape. Insert a folded loop at one corner and stitch it securely.'),
('Soap pocket',12,28,25,'Cotton cord','Hem both short ends. Fold into a 10 cm envelope with overlapping flaps inside. Sew sides, turn out and add a hanging loop.'),
('Spill cloth',14,18,15,'Absorbent terry and thread','Round off corners. Zigzag around the edge twice to contain loops. Wash and dry before use.')]
}
SUPPLIES={'Denim':'A bag to attach it to','Lace':'Backing fabric','Velvet':'Matching lining','Satin':'Fine needle','Corduroy':'Bag or jacket','Fleece':'Non-fraying fleece','Mesh':'Binding tape and bag','Chiffon':'Fine needle','Knitted':'Stretch needle','Terry Cloth':'Cotton binding'}
CATALOG={}
for label,(title,w,h,steps) in PROJECTS.items():
    CATALOG[label]=(title,w,h,steps,25,SUPPLIES[label])
    for i,(title,w,h,minutes,materials,steps) in enumerate(EXTRA[label],1):
        CATALOG[f'{label}:{i}']=(title,w,h,steps,minutes,materials)
