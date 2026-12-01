function results = run_image_quadtree_pilot(maxNewBlocks,imageFile,imageSize)
%RUN_IMAGE_QUADTREE_PILOT Compare 2D tree and coefficient-only denoising.
% Run with no arguments and repeat to resume a paused run. Use 'check' as
% the first argument to test the quadtree and Toolbox layouts without fitting.
% The second argument names a 512-by-512 source image (default Lena).
% The third argument selects the working size: 128 (default) or 512.
% Example: run_image_quadtree_pilot([], 'lena.bmp', 512)

if nargin < 1 || isempty(maxNewBlocks)
    maxNewBlocks = 40;
end
checkOnly = (ischar(maxNewBlocks) || isstring(maxNewBlocks)) && ...
    strcmp(maxNewBlocks,'check');
if ~checkOnly
    validateattributes(maxNewBlocks,{'numeric'}, ...
        {'scalar','real','finite','integer','positive'});
end
if nargin < 3 || isempty(imageSize)
    imageSize = 128;
end
validateattributes(imageSize,{'numeric'}, ...
    {'scalar','real','finite','integer','positive'});
imageSize = double(imageSize);
if ~ismember(imageSize,[128 512])
    error('Choose an image size of 128 or 512.');
end
required = {'wavedec2','waverec2','detcoef2','dwtmode'};
missing = required(cellfun(@(name) exist(name,'file') == 0,required));
if ~isempty(missing)
    error('Missing Wavelet Toolbox function(s): %s.',strjoin(missing,', '));
end
if exist('hmt_quadtree_estep','file') ~= 2
    error('Copy hmt_quadtree_estep.m into the same folder as this runner.');
end
workDir = fileparts(mfilename('fullpath'));
if nargin < 2 || isempty(imageFile)
    imageFile = fullfile(workDir,'lena.bmp');
    if exist(imageFile,'file') ~= 2
        imageFile = fullfile(workDir,'..','MATLAB 1D reproduction', ...
            'RICWavelet Toolbox','rwt-master','tests','lena.bmp');
    end
end
imageFile = char(imageFile);
cleanImage = image_fixture(imageFile,imageSize);
[~,imageStem] = fileparts(imageFile);
imageLabel = [upper(imageStem(1)) imageStem(2:end)];
if imageSize == 128 && strcmpi(imageStem,'lena')
    % Preserve the original checkpoint and output names for existing runs.
    baseName = 'lena_quadtree_pilot';
else
    baseName = sprintf('%s_%d_quadtree_pilot',lower(imageStem),imageSize);
end
settings = struct();
settings.version = 1;
settings.levels = 3;
settings.noiseSigma = 15;
settings.noiseSeed = 20270103;
settings.permutationCount = 20;
settings.wavelets = {'haar','db2','db4','db6','sym3','sym4','coif1'};
settings.orientations = {'horizontal','vertical','diagonal'};
settings.startCount = 2;
settings.blockIterations = 250;
settings.minInitialIterations = 30;
settings.tolerance = 1e-7;
settings.probabilityFloor = 1e-10;

previousMode = dwtmode('status','nodisp');
restoreMode = onCleanup(@() dwtmode(previousMode,'nodisp')); %#ok<NASGU>
dwtmode('per','nodisp');
previousRandomState = rng;
restoreRandomState = onCleanup(@() rng(previousRandomState)); %#ok<NASGU>
rng(settings.noiseSeed,'twister');
noisyImage = cleanImage+settings.noiseSigma*randn(size(cleanImage));
inputMSE = image_mse(cleanImage,noisyImage);
verify_quadtree();
if checkOnly
    for wavelet = settings.wavelets
        decompose_image(noisyImage,wavelet{1},settings.levels);
    end
    fprintf(['%s %d x %d: quadtree inference and all seven Toolbox ', ...
        'round trips passed.\n'],imageLabel,imageSize,imageSize);
    results = struct('checksPassed',true);
    return
end

resultsDir = fullfile(workDir,'results');
if exist(resultsDir,'dir') ~= 7
    mkdir(resultsDir);
end
checkpoint = fullfile(resultsDir,[baseName '_checkpoint_v1.mat']);
waveletCount = numel(settings.wavelets);
nOrient = numel(settings.orientations);
if exist(checkpoint,'file') == 2
    saved = load(checkpoint,'progress');
    progress = saved.progress;
    if ~isequal(progress.settings,settings) || ...
            ~isequal(progress.cleanImage,cleanImage) || ...
            ~isequal(progress.noisyImage,noisyImage)
        error(['Checkpoint settings or image differ. Move the old ', ...
            'checkpoint to another name to start this experiment.']);
    end
else
    progress = struct();
    progress.settings = settings;
    progress.cleanImage = cleanImage;
    progress.noisyImage = noisyImage;
    progress.fits = cell(waveletCount,nOrient,settings.startCount);
    progress.entries = cell(waveletCount,1);
end
fprintf('%s quadtree pilot | %d x %d | sigma %.1f | input MSE %.5f\n', ...
    imageLabel,imageSize,imageSize,settings.noiseSigma,inputMSE);
blocks = 0;
for w = 1:waveletCount
    if ~isempty(progress.entries{w})
        continue
    end
    wavelet = settings.wavelets{w};
    [coefficients,bookkeeping,detailIndices,geometry] = ...
        decompose_image(noisyImage,wavelet,settings.levels);
    for o = 1:nOrient
        details = cellfun(@(idx) coefficients(idx),detailIndices(o,:), ...
            'UniformOutput',false);
        for s = 1:settings.startCount
            fit = progress.fits{w,o,s};
            if isempty(fit)
                fit = initialize_fit(details,settings.noiseSigma^2,s);
            end
            while ~fit.converged && blocks < maxNewBlocks
                fit = train_block(details,geometry,fit,settings);
                progress.fits{w,o,s} = fit;
                save_progress(checkpoint,progress);
                blocks = blocks+1;
                fprintf('%-6s %-10s start %d | %5d iter | rel %.2e | conv %d\n', ...
                    wavelet,settings.orientations{o},s,fit.iterations, ...
                    fit.relativeChange,fit.converged);
            end
            if ~fit.converged
                results = progress;
                results.complete = false;
                fprintf(['Paused after %d blocks. %d/%d wavelets scored. ', ...
                    'Repeat the same command to resume.\n'],blocks,w-1,waveletCount);
                return
            end
        end
    end
    fits = reshape(progress.fits(w,:,:),nOrient,settings.startCount);
    progress.entries{w} = evaluate_wavelet(cleanImage,inputMSE, ...
        wavelet,coefficients,bookkeeping,detailIndices,geometry, ...
        fits,settings,settings.noiseSeed+1000*w);
    save_progress(checkpoint,progress);
    entry = progress.entries{w};
    fprintf('  %s scored | local MSE %.5f | tree MSE %.5f | tree gain %+.5f\n', ...
        wavelet,entry.localMSE,entry.fullMSE,entry.treeGain);
end
results = progress;
results.complete = true;
results.sourceImage = imageFile;
results.inputMSE = inputMSE;
results.inputPSNR = 10*log10(255^2/inputMSE);
save(fullfile(resultsDir,[baseName '.mat']),'results');
report = make_report(results,imageLabel);
reportFile = fullfile(resultsDir,[baseName '_report.txt']);
fid = fopen(reportFile,'wt');
if fid < 0
    error('Could not write %s.',reportFile);
end
closeReport = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s',report);
fprintf('\n%s',report);
end

function clean = image_fixture(imageFile,imageSize)
if exist(imageFile,'file') ~= 2
    error(['Source image missing at %s. Put it in the current folder ', ...
        'or pass its full path as the second argument.'],imageFile);
end
[pixels,map] = imread(imageFile);
if ~isempty(map)
    indices = double(pixels);
    if isinteger(pixels) || islogical(pixels)
        indices = indices+1;
    end
    grayMap = 255*(map*[0.299;0.587;0.114]);
    clean = reshape(grayMap(indices(:)),size(pixels));
else
    clean = double(pixels);
    if isinteger(pixels)
        clean = clean*(255/double(intmax(class(pixels))));
    elseif islogical(pixels)
        clean = clean*255;
    end
    if size(clean,3) == 3
        clean = 0.299*clean(:,:,1)+0.587*clean(:,:,2)+0.114*clean(:,:,3);
    end
end
assert(isequal(size(clean),[512 512]) && all(isfinite(clean(:))) && ...
    min(clean(:)) >= 0 && max(clean(:)) <= 255+1e-10, ...
    'Expected a 512-by-512 image with intensity range 0 to 255.');
% Average 4-by-4 blocks at 128 pixels and use the original grid at 512.
for step = 1:log2(512/imageSize)
    clean = (clean(1:2:end,1:2:end)+clean(2:2:end,1:2:end)+ ...
             clean(1:2:end,2:2:end)+clean(2:2:end,2:2:end))/4;
end
end

function [c,s,indices,geometry] = decompose_image(image,wavelet,levels)
[c,s] = wavedec2(image,levels,wavelet);
c = c(:).';
expected = (2.^((1:levels).'-1))*(size(image)/2^levels);
assert(numel(c) == numel(image) && isequal(s(2:end-1,:),expected) && ...
    isequal(s(1,:),expected(1,:)), ...
    'Unexpected periodized DWT layout for %s.',wavelet);
indices = cell(3,levels);
offset = prod(s(1,:));
for level = 1:levels
    n = prod(s(level+1,:));
    [h,v,d] = detcoef2('all',c,s,levels-level+1);
    fromToolbox = {h,v,d};
    for o = 1:3
        indices{o,level} = offset+(1:n);
        assert(isequal(c(indices{o,level}),fromToolbox{o}(:).'), ...
            'Orientation coefficient order disagrees with detcoef2.');
        offset = offset+n;
    end
end
reconstructed = waverec2(c,s,wavelet);
assert(isequal(size(reconstructed),size(image)) && ...
    max(abs(reconstructed(:)-image(:))) < 1e-6, ...
    '2D wavelet reconstruction check failed for %s.',wavelet);
geometry = quadtree_geometry(s(2:end-1,:));
end

function geometry = quadtree_geometry(shapes)
levels = size(shapes,1);
geometry.children = cell(1,levels);
geometry.parent = cell(1,levels);
for level = 2:levels
    assert(isequal(shapes(level,:),2*shapes(level-1,:)), ...
        'Adjacent detail grids must have exactly dyadic dimensions.');
    grid = reshape(1:prod(shapes(level,:)),shapes(level,:));
    a = grid(1:2:end,1:2:end);
    b = grid(2:2:end,1:2:end);
    c = grid(1:2:end,2:2:end);
    d = grid(2:2:end,2:2:end);
    child = [a(:).';b(:).';c(:).';d(:).'];
    parent = zeros(1,numel(grid));
    parent(child(:)) = repelem(1:size(child,2),4);
    geometry.children{level} = child;
    geometry.parent{level} = parent;
end
end

function fit = initialize_fit(details,noiseVariance,start)
levels = numel(details);
model.variance = zeros(2,levels);
if start == 1
    model.root = [0.5;0.5];
    transition = [0.85 0.15;0.15 0.85];
else
    model.root = [0.75;0.25];
    transition = [0.90 0.35;0.10 0.65];
end
model.transition = repmat(transition,1,1,levels);
for level = 1:levels
    squared = sort(details{level}.^2);
    split = floor(numel(squared)*(0.5+0.25*(start-1)));
    small = max(noiseVariance,mean(squared(1:split)));
    large = max(small*(1.05+0.15*(start-1)),mean(squared(split+1:end)));
    model.variance(:,level) = [small;large];
end
fit = struct('model',model,'iterations',0,'relativeChange',Inf, ...
    'logLikelihood',NaN,'converged',false);
end

function fit = train_block(details,geometry,fit,settings)
model = fit.model;
[ll,gamma,counts] = hmt_quadtree_estep(details,geometry,model);
for iter = 1:settings.blockIterations
    model.root = binary_probability(sum(gamma{1},2),model.root, ...
        settings.probabilityFloor);
    for level = 1:numel(details)
        mass = sum(gamma{level},2);
        moment = gamma{level}*(details{level}(:).^2);
        occupied = mass > 0;
        model.variance(occupied,level) = max(settings.noiseSigma^2, ...
            moment(occupied)./mass(occupied));
        if level > 1
            model.transition(:,:,level) = binary_probability( ...
                counts(:,:,level),model.transition(:,:,level), ...
                settings.probabilityFloor);
        end
    end
    [newLL,gamma,counts] = hmt_quadtree_estep(details,geometry,model);
    relativeChange = (newLL-ll)/max(1,abs(ll));
    if ~isfinite(relativeChange) || relativeChange < -1e-9
        error('Quadtree EM failed its likelihood check (change %.3g).', ...
            relativeChange);
    end
    ll = newLL;
    fit.iterations = fit.iterations+1;
    fit.relativeChange = abs(relativeChange);
    if fit.iterations >= settings.minInitialIterations && ...
            fit.relativeChange <= settings.tolerance
        fit.converged = true;
        break
    end
end
fit.model = model;
fit.logLikelihood = ll;
end

function probability = binary_probability(counts,previous,floorValue)
total = sum(counts,1);
present = total > 0;
first = counts(1,present)./total(present);
first = max(floorValue,min(first,1-floorValue));
probability = previous;
probability(:,present) = [first;1-first];
end

function entry = evaluate_wavelet(clean,inputMSE,wavelet,c,s,indices, ...
        geometry,fits,settings,permutationSeed)
noiseVariance = settings.noiseSigma^2;
models = cell(1,3);
details = cell(1,3);
selectedStart = zeros(1,3);
full = c;
local = c;
logLikelihood = 0;
globalComplexity = zeros(1,3);
parentChildInformation = zeros(1,3);
for o = 1:3
    [~,selectedStart(o)] = max(cellfun(@(fit) fit.logLikelihood,fits(o,:)));
    model = fits{o,selectedStart(o)}.model;
    models{o} = model;
    data = cellfun(@(idx) c(idx),indices(o,:),'UniformOutput',false);
    details{o} = data;
    [ll,posterior] = hmt_quadtree_estep(data,geometry,model);
    logLikelihood = logLikelihood+ll;
    [globalComplexity(o),parentChildInformation(o)] = ...
        model_information(data,model);
    prior = model.root;
    for level = 1:numel(data)
        if level > 1
            prior = model.transition(:,:,level)*prior;
        end
        variance = model.variance(:,level);
        x = data{level};
        localLog = log(prior)-0.5*(log(2*pi*variance)+x.^2./variance);
        localWeights = exp(localLog-max(localLog,[],1));
        localWeights = localWeights./sum(localWeights,1);
        full(indices{o,level}) = shrink(x,posterior{level},variance,noiseVariance);
        local(indices{o,level}) = shrink(x,localWeights,variance,noiseVariance);
    end
end
entry.wavelet = wavelet;
entry.selectedStart = selectedStart;
entry.logLikelihoodPerDetail = logLikelihood/(numel(c)-prod(s(1,:)));
entry.globalComplexity = mean(globalComplexity);
entry.parentChildInformation = mean(parentChildInformation);
entry.fullEstimate = waverec2(full,s,wavelet);
entry.localEstimate = waverec2(local,s,wavelet);
entry.fullMSE = image_mse(clean,entry.fullEstimate);
entry.localMSE = image_mse(clean,entry.localEstimate);
entry.localGain = inputMSE-entry.localMSE;
entry.treeGain = entry.localMSE-entry.fullMSE;
entry.totalGain = inputMSE-entry.fullMSE;
entry.fullPSNR = 10*log10(255^2/entry.fullMSE);
rng(permutationSeed,'twister');
entry.shuffledTreeGain = zeros(1,settings.permutationCount);
for k = 1:settings.permutationCount
    shuffled = c;
    for o = 1:3
        data = details{o};
        orders = cell(1,numel(data));
        for level = 1:numel(data)
            orders{level} = randperm(numel(data{level}));
            data{level} = data{level}(orders{level});
        end
        model = models{o};
        [~,posterior] = hmt_quadtree_estep(data,geometry,model);
        for level = 1:numel(data)
            idx = indices{o,level};
            shuffled(idx(orders{level})) = shrink(data{level}, ...
                posterior{level},model.variance(:,level),noiseVariance);
        end
    end
    shuffledMSE = image_mse(clean,waverec2(shuffled,s,wavelet));
    entry.shuffledTreeGain(k) = entry.localMSE-shuffledMSE;
end
entry.alignmentAdvantage = entry.treeGain-mean(entry.shuffledTreeGain);
entry.shuffledAsGood = sum(entry.shuffledTreeGain >= entry.treeGain);
entry.shuffleWorseThanLocal = sum(entry.shuffledTreeGain < 0);
entry.models = models;
end

function estimate = shrink(values,posterior,variance,noiseVariance)
estimate = values.*((1-noiseVariance./variance).'*posterior);
end

function [globalComplexity,information] = model_information(details,model)
prior = model.root;
rootCount = numel(details{1});
entropy = @(p) -sum(p.*log2(p),1);
globalComplexity = rootCount*entropy(prior);
information = 0;
nodes = sum(cellfun(@numel,details));
for level = 2:numel(details)
    transition = model.transition(:,:,level);
    n = numel(details{level});
    conditional = entropy(transition)*prior;
    prior = transition*prior;
    globalComplexity = globalComplexity+n*conditional;
    information = information+n*(entropy(prior)-conditional);
end
globalComplexity = globalComplexity/nodes;
information = information/(nodes-rootCount);
end

function value = image_mse(clean,estimate)
value = mean((clean(:)-estimate(:)).^2);
end

function save_progress(checkpoint,progress)
staging = [tempname(fileparts(checkpoint)),'.mat'];
save(staging,'progress');
[ok,message] = movefile(staging,checkpoint,'f');
if ~ok
    error('Checkpoint replacement failed. Recovery file %s. %s', ...
        staging,message);
end
end

function report = make_report(results,imageLabel)
rows = [results.entries{:}];
imageSize = size(results.cleanImage,1);
levels = results.settings.levels;
if imageSize == 128
    sampling = 'from 4 x 4 block averaging';
else
    sampling = 'at native resolution';
end
lines = {[imageLabel ' quadtree mechanism pilot'], ...
    sprintf('%d x %d %s; %d scales; %d roots per orientation.', ...
        imageSize,imageSize,sampling,levels,(imageSize/2^levels)^2), ...
    sprintf('Paired noise sigma %.1f; input MSE %.5f; input PSNR %.3f dB.', ...
        results.settings.noiseSigma,results.inputMSE,results.inputPSNR), ...
    sprintf('%d/%d fits converged; %d shuffles per wavelet.', ...
        nnz(cellfun(@(fit) fit.converged,results.fits)), ...
        numel(results.fits),results.settings.permutationCount), ...
    ['wavelet     local       tree    local_gain  tree_gain  align_adv ', ...
     '   I_PC      C_global  shuffle>=tree  shuffle<local  PSNR']};
for row = rows
    lines{end+1} = sprintf(['%-7s %10.5f %10.5f %+10.5f %+10.5f %+10.5f ', ...
        '%10.6f %10.6f %7d %14d %10.4f'],row.wavelet,row.localMSE,row.fullMSE, ...
        row.localGain,row.treeGain,row.alignmentAdvantage, ...
        row.parentChildInformation,row.globalComplexity,row.shuffledAsGood, ...
        row.shuffleWorseThanLocal,row.fullPSNR); %#ok<AGROW>
end
[~,treeBest] = min([rows.fullMSE]);
[~,localBest] = min([rows.localMSE]);
[~,likelihoodBest] = max([rows.logLikelihoodPerDetail]);
[~,globalBest] = max([rows.globalComplexity]);
[~,informationBest] = max([rows.parentChildInformation]);
lines{end+1} = sprintf('Minimum full-tree MSE %.5f with %s.', ...
    rows(treeBest).fullMSE,rows(treeBest).wavelet);
lines{end+1} = sprintf('Minimum coefficient-only MSE %.5f with %s.', ...
    rows(localBest).localMSE,rows(localBest).wavelet);
names = {'Likelihood','Global complexity','Parent-child information'};
selected = [likelihoodBest globalBest informationBest];
for i = 1:numel(names)
    row = rows(selected(i));
    lines{end+1} = sprintf('%s selects %s; full-tree MSE %.5f.', ...
        names{i},row.wavelet,row.fullMSE); %#ok<AGROW>
end
info = [rows.parentChildInformation];
quality = -[rows.fullMSE];
lines{end+1} = sprintf(['Spearman rho: parent-child information vs tree gain %.4f; ', ...
    'parent-child information vs negative MSE %.4f; ', ...
    'global complexity vs negative MSE %.4f; likelihood vs negative MSE %.4f.'], ...
    spearman(info,[rows.treeGain]),spearman(info,quality), ...
    spearman([rows.globalComplexity],quality), ...
    spearman([rows.logLikelihoodPerDetail],quality));
report = sprintf('%s\n',lines{:});
end

function rho = spearman(a,b)
% Average ranks for ties. Each row ranks one value against the whole vector.
rankA = sum(a(:) > a,2)+(sum(a(:) == a,2)+1)/2;
rankB = sum(b(:) > b,2)+(sum(b(:) == b,2)+1)/2;
correlation = corrcoef(rankA,rankB);
rho = correlation(1,2);
end

function verify_quadtree()
geometry = quadtree_geometry([2 2;4 4]);
assert(isequal(geometry.children{2}, ...
    [1 3 9 11;2 4 10 12;5 7 13 15;6 8 14 16]), ...
    'The four children must occupy a 2-by-2 block.');
% Two trees, five nodes each. Enumerate all 32 state assignments per tree.
geometry = quadtree_geometry([1 2;2 4]);
data = {[0.7 -0.3],[0.1 -2.0 0.5 0.8, -0.7 0.1 -1.1 0.3]};
model.root = [0.64;0.36];
model.transition = repmat([0.77 0.31;0.23 0.69],1,1,2);
model.variance = [0.9 0.6;2.3 3.5];
[ll,gamma,counts] = hmt_quadtree_estep(data,geometry,model);
exactLL = 0;
exactCounts = zeros(2);
for root = 1:2
    child = geometry.children{2}(:,root).';
    x = [data{1}(root) data{2}(child)];
    weights = zeros(2,5);
    joint = zeros(2,2);
    z = 0;
    for code = 0:31
        states = mod(floor(code./(2.^(0:4))),2)+1;
        prior = model.root(states(1));
        for k = 2:5
            prior = prior*model.transition(states(k),states(1),2);
        end
        indices = sub2ind([2 2],states,[1 2 2 2 2]);
        variance = model.variance(indices);
        mass = prior*prod(exp(-x.^2./(2*variance))./sqrt(2*pi*variance));
        z = z+mass;
        for k = 1:5
            weights(states(k),k) = weights(states(k),k)+mass;
        end
        for k = 2:5
            joint(states(k),states(1)) = joint(states(k),states(1))+mass;
        end
    end
    exactLL = exactLL+log(z);
    exactCounts = exactCounts+joint/z;
    diff = [gamma{1}(:,root) gamma{2}(:,child)]-weights/z;
    assert(max(abs(diff(:))) < 1e-12,'Quadtree posterior check failed.');
end
diff = exactCounts-counts(:,:,2);
assert(abs(ll-exactLL) < 1e-12 && max(abs(diff(:))) < 1e-12, ...
    'Quadtree likelihood or transition count check failed.');
end
