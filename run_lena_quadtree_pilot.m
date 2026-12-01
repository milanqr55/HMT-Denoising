function results = run_lena_quadtree_pilot(maxNewBlocks,imageFile,imageSize)
%RUN_LENA_QUADTREE_PILOT Preserve the original Lena pilot entry point.
% The implementation is shared with run_image_quadtree_pilot in this folder.

if nargin < 1
    maxNewBlocks = [];
end
if nargin < 2
    imageFile = [];
end
if nargin < 3
    imageSize = [];
end
results = run_image_quadtree_pilot(maxNewBlocks,imageFile,imageSize);
end
