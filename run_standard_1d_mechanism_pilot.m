function results = run_standard_1d_mechanism_pilot( ...
        signalName,blockIterations,maxNewBlocks)
%RUN_STANDARD_1D_MECHANISM_PILOT Fit the HMT to a standard test signal.
%   Bumps is used by default. Doppler can be run with the same protocol.
%   The centered clean signal is scaled to the Lorenz x signal power, then
%   corrupted by unit-variance white Gaussian noise. Eight wavelets receive
%   two independent starts. Work is checkpointed after each EM block.

if nargin < 1 || isempty(signalName)
    signalName = 'Bumps';
end
if nargin < 2 || isempty(blockIterations)
    blockIterations = 250;
end
if nargin < 3 || isempty(maxNewBlocks)
    maxNewBlocks = 40;
end
validate_positive_integer(blockIterations,'blockIterations');
validate_positive_integer(maxNewBlocks,'maxNewBlocks');

requiredFunctions = {'wavedec','waverec','trainEM_t','hmt_estep', ...
    'evaluate_lorenz_denoising_model','generate_lorenz_uniform_fixture', ...
    'generate_standard_1d_fixture'};
missingFunctions = requiredFunctions(cellfun(@(name) ...
    exist(name,'file') ~= 2,requiredFunctions));
if ~isempty(missingFunctions)
    error('run_standard_1d_mechanism_pilot:MissingFiles', ...
        'Missing required MATLAB function(s): %s.', ...
        strjoin(missingFunctions,', '));
end
if exist('dwtmode','file') == 2
    dwtmode('per','nodisp');
end

lorenzFixture = generate_lorenz_uniform_fixture();
targetPower = mean(double(lorenzFixture.x(:)).^2);
signalLength = 4096;
fixture = generate_standard_1d_fixture( ...
    signalName,signalLength,targetPower);
cleanSignal = double(fixture.signal(:).');
levelCount = round(log2(signalLength));
noiseVariance = 1;
noiseSeed = signal_noise_seed(fixture.name);
rng(noiseSeed,'twister');
addedNoise = sqrt(noiseVariance)*randn(size(cleanSignal));
noisySignal = cleanSignal+addedNoise;
inputMSE = mean(addedNoise.^2);
inputSNR = signal_to_noise_ratio(cleanSignal,addedNoise);

wavelets = {'haar','db2','db4','db6','sym3','sym4','coif1','dmey'};
startNames = {'cold_1','cold_2'};
permutationCount = 20;
logLikelihoodTolerance = 1e-7;
runnerDirectory = fileparts(mfilename('fullpath'));
resultsDirectory = fullfile(runnerDirectory,'results');
if exist(resultsDirectory,'dir') ~= 7
    mkdir(resultsDirectory);
end
baseName = [lower(fixture.name),'_mechanism_pilot'];
checkpointFile = fullfile(resultsDirectory,[baseName,'_checkpoint_v1.mat']);
if exist(checkpointFile,'file') == 2
    saved = load(checkpointFile,'progress');
    progress = saved.progress;
    validate_checkpoint(progress,fixture,wavelets,startNames, ...
        noiseSeed,noiseVariance,permutationCount,logLikelihoodTolerance);
else
    progress = initialize_progress(fixture,wavelets,startNames, ...
        noiseSeed,noiseVariance,permutationCount,logLikelihoodTolerance);
    save(checkpointFile,'progress');
end

fprintf('%s eight-wavelet mechanism pilot\n',fixture.name);
fprintf('%s\n',repmat('=',1,numel(fixture.name)+32));
fprintf(['N %d; clean power %.6f; noise variance %.3f; input MSE ', ...
    '%.6f; input SNR %.3f dB; tolerance %.1e.\n'],signalLength, ...
    fixture.normalizedPower,noiseVariance,inputMSE,inputSNR, ...
    logLikelihoodTolerance);
fprintf(['This call allows %d new blocks of at most %d EM ', ...
    'iterations.\n'],maxNewBlocks,blockIterations);
fprintf(['wavelet start  block block_iter total_iter conv final_rel ', ...
    '     logL/node\n']);

blocksUsed = 0;
stopRequested = false;
for waveletIndex = 1:numel(wavelets)
    waveletName = wavelets{waveletIndex};
    [coefficients,bookkeeping] = wavedec( ...
        noisySignal,levelCount,waveletName);
    coefficients = double(coefficients(:).');
    if numel(coefficients) ~= signalLength
        error('run_standard_1d_mechanism_pilot:CoefficientLength', ...
            'Wavelet %s returned an incompatible coefficient vector.', ...
            waveletName);
    end

    for startIndex = 1:numel(startNames)
        record = progress.records{waveletIndex,startIndex};
        while ~record_converged(record) && blocksUsed < maxNewBlocks
            firstBlock = ~record.initialized;
            if firstBlock
                initialModel = [];
                minimumIterations = 30;
                if startIndex == 1
                    jitter = 0;
                else
                    jitter = 0.12;
                end
            else
                initialModel = record.candidate.model;
                minimumIterations = 1;
                jitter = 0;
            end
            randomSeed = noiseSeed+1000*waveletIndex+10*startIndex;
            options = training_options(blockIterations, ...
                minimumIterations,initialModel,jitter,randomSeed, ...
                logLikelihoodTolerance);
            candidate = safe_fit(coefficients,options,startNames{startIndex});
            record.blocks = record.blocks+1;
            blocksUsed = blocksUsed+1;
            if ~candidate.finite
                record.status = 'failed';
                record.errorIdentifier = candidate.errorIdentifier;
                record.errorMessage = candidate.errorMessage;
                progress.records{waveletIndex,startIndex} = record;
                save(checkpointFile,'progress');
                error('run_standard_1d_mechanism_pilot:FitFailure', ...
                    'Fit failed for %s, %s: %s',waveletName, ...
                    startNames{startIndex},candidate.errorMessage);
            end
            record.initialized = true;
            record.totalIterations = record.totalIterations+ ...
                candidate.iterations;
            record.candidate = candidate;
            record.status = 'continuing';
            if candidate.converged
                record.status = 'converged';
            end
            progress.records{waveletIndex,startIndex} = record;
            save(checkpointFile,'progress');
            fprintf(['%-7s %-6s %5d %10d %10d   %d  %.3e ', ...
                '%14.8f\n'],waveletName,startNames{startIndex}, ...
                record.blocks,candidate.iterations,record.totalIterations, ...
                candidate.converged, ...
                final_relative_improvement(candidate.model.info), ...
                candidate.logLikelihood/(signalLength-1));
        end
        if blocksUsed >= maxNewBlocks && ~record_converged(record)
            stopRequested = true;
            break;
        end
    end

    if all_wavelet_fits_converged(progress.records,waveletIndex) && ...
            ~progress.completed(waveletIndex)
        records = progress.records(waveletIndex,:);
        selectedStart = select_fit(records);
        selectedRecord = records{selectedStart};
        permutationSeed = noiseSeed+900000+1000*waveletIndex;
        entry = evaluate_lorenz_denoising_model( ...
            selectedRecord.candidate.model,waveletName,coefficients, ...
            bookkeeping,cleanSignal,noisySignal,noiseVariance, ...
            permutationCount,permutationSeed);
        entry.selectedStart = startNames{selectedStart};
        entry.selectedStartIndex = selectedStart;
        entry.selectedIterations = selectedRecord.totalIterations;
        entry.selectedBlocks = selectedRecord.blocks;
        entry.finalRelativeImprovement = final_relative_improvement( ...
            selectedRecord.candidate.model.info);
        entry.finalParameterChange = final_parameter_change( ...
            selectedRecord.candidate.model.info);
        entry.alignmentAdvantage = entry.treeMSEGain- ...
            entry.permutedTreeGainMean;
        entry.gainIdentityError = abs(entry.totalMSEGain- ...
            (entry.representationGain+entry.treeMSEGain));
        if entry.gainIdentityError > 1e-12
            error('run_standard_1d_mechanism_pilot:GainIdentity', ...
                'The denoising-gain identity failed for %s.',waveletName);
        end
        progress.entries{waveletIndex} = entry;
        progress.completed(waveletIndex) = true;
        save(checkpointFile,'progress');
    end

    if stopRequested
        break;
    end
end

[completedWavelets,convergedFits,totalWavelets,totalFits] = ...
    progress_counts(progress);
fprintf('\nProgress: %d/%d wavelets complete; %d/%d fits converged.\n', ...
    completedWavelets,totalWavelets,convergedFits,totalFits);
if completedWavelets < totalWavelets
    results = struct();
    results.complete = false;
    results.completedWavelets = completedWavelets;
    results.totalWavelets = totalWavelets;
    results.convergedFits = convergedFits;
    results.totalFits = totalFits;
    results.blocksUsedThisCall = blocksUsed;
    results.checkpointFile = checkpointFile;
    fprintf(['Run paused normally after %d new blocks. Call the same ', ...
        'command again to continue.\n'],blocksUsed);
    return;
end

results = assemble_results(progress,fixture,cleanSignal,noisySignal, ...
    addedNoise,wavelets,startNames,noiseVariance,noiseSeed, ...
    permutationCount,logLikelihoodTolerance,inputMSE,inputSNR);
save(fullfile(resultsDirectory,[baseName,'.mat']),'results');
write_outputs(resultsDirectory,baseName,results);
reportText = format_report(results);
write_text_file(fullfile(resultsDirectory,[baseName,'_report.txt']), ...
    reportText);
fprintf('\n%s',reportText);
end

function seed = signal_noise_seed(signalName)
switch lower(signalName)
    case 'bumps'
        seed = 20270101;
    case 'doppler'
        seed = 20270102;
    case 'blocks'
        seed = 20270103;
    case 'heavisine'
        seed = 20270104;
    otherwise
        error('run_standard_1d_mechanism_pilot:SignalSeed', ...
            'No noise seed is assigned to %s.',signalName);
end
end

function progress = initialize_progress(fixture,wavelets,startNames, ...
        noiseSeed,noiseVariance,permutationCount,tolerance)
progress = struct();
progress.version = 1;
progress.signalName = fixture.name;
progress.signalLength = fixture.signalLength;
progress.targetPower = fixture.targetPower;
progress.wavelets = wavelets;
progress.startNames = startNames;
progress.noiseSeed = noiseSeed;
progress.noiseVariance = noiseVariance;
progress.permutationCount = permutationCount;
progress.logLikelihoodTolerance = tolerance;
progress.records = cell(numel(wavelets),numel(startNames));
progress.entries = cell(1,numel(wavelets));
progress.completed = false(1,numel(wavelets));
for waveletIndex = 1:numel(wavelets)
    for startIndex = 1:numel(startNames)
        progress.records{waveletIndex,startIndex} = ...
            record_template(startNames{startIndex});
    end
end
end

function record = record_template(startName)
record = struct('start',startName,'initialized',false,'blocks',0, ...
    'totalIterations',0,'status','pending','candidate',[], ...
    'errorIdentifier','','errorMessage','');
end

function options = training_options(maximumIterations,minimumIterations, ...
        initialModel,jitter,randomSeed,tolerance)
options = struct();
options.minIter = minimumIterations;
options.maxIter = maximumIterations;
options.logLikelihoodTolerance = tolerance;
options.convergenceMode = 'likelihood';
options.parameterTolerance = 0.05;
options.varianceFloor = 1e-8;
options.variancePriorStrength = 0;
options.variancePriorTarget = 'level_energy';
options.initialMixtureIterations = 30;
options.zeroMean = true;
options.mergeStates = false;
options.mergeTolerance = 0.05;
options.mergeIfNotConverged = false;
options.initializationJitter = jitter;
options.randomSeed = randomSeed;
options.initialModel = initialModel;
end

function candidate = safe_fit(coefficients,options,startName)
candidate = candidate_template(startName);
try
    [ES,POS,MU,SI,pS,converged,info] = ...
        trainEM_t(coefficients,2,options);
    [~,~,logLikelihood] = hmt_estep(coefficients,ES,POS,MU,SI);
    candidate.finite = isfinite(logLikelihood) && ...
        all(isfinite([ES(:);POS(:);MU(:);SI(:);pS(:)])) && ...
        all(SI(:) > 0);
    candidate.converged = converged;
    candidate.iterations = info.iterations;
    candidate.logLikelihood = logLikelihood;
    candidate.model = struct('ES',ES,'POS',POS,'MU',MU,'SI',SI, ...
        'pS',pS,'info',info);
catch exception
    candidate.errorIdentifier = exception.identifier;
    candidate.errorMessage = exception.message;
    fprintf('Fit %s failed: %s\n',startName,exception.message);
end
end

function candidate = candidate_template(startName)
candidate = struct('start',startName,'finite',false,'converged',false, ...
    'iterations',NaN,'logLikelihood',-Inf,'model',[], ...
    'errorIdentifier','','errorMessage','');
end

function value = record_converged(record)
value = record.initialized && ~isempty(record.candidate) && ...
    record.candidate.finite && record.candidate.converged;
end

function value = all_wavelet_fits_converged(records,waveletIndex)
value = true;
for startIndex = 1:size(records,2)
    if ~record_converged(records{waveletIndex,startIndex})
        value = false;
        return;
    end
end
end

function selected = select_fit(records)
values = NaN(1,numel(records));
for index = 1:numel(records)
    if ~record_converged(records{index})
        error('run_standard_1d_mechanism_pilot:UnconvergedSelection', ...
            'A model was offered for selection before it converged.');
    end
    values(index) = records{index}.candidate.logLikelihood;
end
[~,selected] = max(values);
end

function value = final_relative_improvement(info)
history = info.penalizedObjective;
if numel(history) < 2
    value = NaN;
else
    value = abs(history(end)-history(end-1))/ ...
        max(1,abs(history(end-1)));
end
end

function value = final_parameter_change(info)
if isempty(info.parameterChange)
    value = NaN;
else
    value = info.parameterChange(end);
end
end

function [completedWavelets,convergedFits,totalWavelets,totalFits] = ...
        progress_counts(progress)
completedWavelets = sum(progress.completed);
totalWavelets = numel(progress.completed);
convergedFits = 0;
totalFits = numel(progress.records);
for index = 1:numel(progress.records)
    if record_converged(progress.records{index})
        convergedFits = convergedFits+1;
    end
end
end

function results = assemble_results(progress,fixture,cleanSignal, ...
        noisySignal,addedNoise,wavelets,startNames,noiseVariance, ...
        noiseSeed,permutationCount,tolerance,inputMSE,inputSNR)
results = struct();
results.version = 1;
results.description = [fixture.name,' eight-wavelet mechanism pilot'];
results.fixture = fixture;
results.cleanSignal = cleanSignal;
results.noisySignal = noisySignal;
results.addedNoise = addedNoise;
results.noiseVariance = noiseVariance;
results.noiseSeed = noiseSeed;
results.inputMSE = inputMSE;
results.inputSNR = inputSNR;
results.wavelets = wavelets;
results.startNames = startNames;
results.permutationCount = permutationCount;
results.logLikelihoodTolerance = tolerance;
results.records = progress.records;
results.entries = progress.entries;
results.summary = summarize_entries(progress.entries,wavelets);
end

function summary = summarize_entries(entries,wavelets)
rows = [entries{:}];
mse = [rows.fullTreeMSE];
localMSE = [rows.localMSE];
likelihood = [rows.logLikelihoodPerNode];
globalComplexity = [rows.globalComplexity];
identifiableComplexity = [rows.identifiableComplexity];
stateInformation = [rows.stateMutualInformation];
treeGain = [rows.treeMSEGain];
[oracleMSE,oracleIndex] = min(mse);
[localOracleMSE,localOracleIndex] = min(localMSE);
[~,likelihoodIndex] = max(likelihood);
[~,globalIndex] = max(globalComplexity);
[~,identifiableIndex] = max(identifiableComplexity);
[~,stateIndex] = max(stateInformation);
[maximumTreeGain,treeIndex] = max(treeGain);
summary = struct();
summary.oracleWavelet = wavelets{oracleIndex};
summary.oracleMSE = oracleMSE;
summary.localOracleWavelet = wavelets{localOracleIndex};
summary.localOracleMSE = localOracleMSE;
summary.likelihoodWavelet = wavelets{likelihoodIndex};
summary.likelihoodMSE = mse(likelihoodIndex);
summary.globalWavelet = wavelets{globalIndex};
summary.globalMSE = mse(globalIndex);
summary.identifiableWavelet = wavelets{identifiableIndex};
summary.identifiableMSE = mse(identifiableIndex);
summary.stateInformationWavelet = wavelets{stateIndex};
summary.stateInformationMSE = mse(stateIndex);
summary.maximumTreeGainWavelet = wavelets{treeIndex};
summary.maximumTreeGain = maximumTreeGain;
summary.spearmanLikelihoodQuality = ...
    spearman_correlation(likelihood,-mse);
summary.spearmanGlobalQuality = ...
    spearman_correlation(globalComplexity,-mse);
summary.spearmanIdentifiableQuality = ...
    spearman_correlation(identifiableComplexity,-mse);
summary.spearmanStateQuality = ...
    spearman_correlation(stateInformation,-mse);
summary.spearmanStateTreeGain = ...
    spearman_correlation(stateInformation,treeGain);
end

function value = spearman_correlation(first,second)
firstRank = tied_rank(first);
secondRank = tied_rank(second);
firstRank = firstRank-mean(firstRank);
secondRank = secondRank-mean(secondRank);
denominator = sqrt(sum(firstRank.^2)*sum(secondRank.^2));
if denominator <= 0
    value = NaN;
else
    value = sum(firstRank.*secondRank)/denominator;
end
end

function ranks = tied_rank(values)
[sortedValues,order] = sort(values);
ranks = zeros(size(values));
first = 1;
while first <= numel(values)
    last = first;
    while last < numel(values) && sortedValues(last+1) == sortedValues(first)
        last = last+1;
    end
    ranks(order(first:last)) = (first+last)/2;
    first = last+1;
end
end

function write_outputs(directory,baseName,results)
write_attempt_csv(directory,baseName,results);
write_summary_csv(directory,baseName,results);
write_permutation_csv(directory,baseName,results);
end

function write_attempt_csv(directory,baseName,results)
rowCount = numel(results.wavelets)*numel(results.startNames);
wavelet = cell(rowCount,1);
start = cell(rowCount,1);
blocks = zeros(rowCount,1);
totalIterations = zeros(rowCount,1);
converged = false(rowCount,1);
logLikelihoodPerNode = zeros(rowCount,1);
finalRelativeImprovement = zeros(rowCount,1);
finalParameterChange = zeros(rowCount,1);
row = 0;
nodeCount = numel(results.cleanSignal)-1;
for waveletIndex = 1:numel(results.wavelets)
    for startIndex = 1:numel(results.startNames)
        row = row+1;
        record = results.records{waveletIndex,startIndex};
        wavelet{row} = results.wavelets{waveletIndex};
        start{row} = results.startNames{startIndex};
        blocks(row) = record.blocks;
        totalIterations(row) = record.totalIterations;
        converged(row) = record.candidate.converged;
        logLikelihoodPerNode(row) = ...
            record.candidate.logLikelihood/nodeCount;
        finalRelativeImprovement(row) = ...
            final_relative_improvement(record.candidate.model.info);
        finalParameterChange(row) = ...
            final_parameter_change(record.candidate.model.info);
    end
end
T = table(wavelet,start,blocks,totalIterations,converged, ...
    logLikelihoodPerNode,finalRelativeImprovement,finalParameterChange);
writetable(T,fullfile(directory,[baseName,'_attempts.csv']));
end

function write_summary_csv(directory,baseName,results)
rows = [results.entries{:}];
T = table({rows.wavelet}.',{rows.selectedStart}.', ...
    [rows.selectedIterations].',[rows.finalRelativeImprovement].', ...
    [rows.logLikelihoodPerNode].',[rows.globalComplexity].', ...
    [rows.identifiableComplexity].',[rows.klInformation].', ...
    [rows.stateMutualInformation].',[rows.inputMSE].', ...
    [rows.localMSE].',[rows.fullTreeMSE].', ...
    [rows.representationGain].',[rows.treeMSEGain].', ...
    [rows.totalMSEGain].',[rows.treeGainFraction].', ...
    [rows.permutedTreeGainMean].',[rows.alignmentAdvantage].', ...
    [rows.permutationPValue].',[rows.fullTreeSNR].', ...
    [rows.fullTreeSNRGain].',[rows.minimumObservedVariance].', ...
    [rows.signalVarianceFloorCount].',[rows.gainIdentityError].', ...
    'VariableNames',{'wavelet','selectedStart','selectedIterations', ...
    'finalRelativeImprovement','logLikelihoodPerNode', ...
    'globalComplexity','identifiableComplexity','klInformation', ...
    'parentChildStateInformation','inputMSE','localMSE','fullTreeMSE', ...
    'representationLocalGain','treeInferenceGain','totalDenoisingGain', ...
    'treeGainFraction','permutedTreeGainMean','alignmentAdvantage', ...
    'permutationPValue','fullTreeSNRdB','fullTreeSNRGainDB', ...
    'minimumObservedVariance','signalVarianceFloorCount', ...
    'gainIdentityError'});
writetable(T,fullfile(directory,[baseName,'_summary.csv']));
end

function write_permutation_csv(directory,baseName,results)
rowCount = numel(results.wavelets)*results.permutationCount;
wavelet = cell(rowCount,1);
permutation = zeros(rowCount,1);
alignedTreeGain = zeros(rowCount,1);
permutedTreeGain = zeros(rowCount,1);
alignmentAdvantage = zeros(rowCount,1);
row = 0;
for waveletIndex = 1:numel(results.wavelets)
    entry = results.entries{waveletIndex};
    for permutationIndex = 1:results.permutationCount
        row = row+1;
        wavelet{row} = entry.wavelet;
        permutation(row) = permutationIndex;
        alignedTreeGain(row) = entry.treeMSEGain;
        permutedTreeGain(row) = ...
            entry.permutedTreeMSEGain(permutationIndex);
        alignmentAdvantage(row) = entry.treeMSEGain- ...
            entry.permutedTreeMSEGain(permutationIndex);
    end
end
T = table(wavelet,permutation,alignedTreeGain, ...
    permutedTreeGain,alignmentAdvantage);
writetable(T,fullfile(directory,[baseName,'_permutations.csv']));
end

function text = format_report(results)
lines = {};
lines{end+1} = sprintf('%s eight-wavelet mechanism pilot', ...
    results.fixture.name); %#ok<AGROW>
lines{end+1} = repmat('-',1,numel(lines{end})); %#ok<AGROW>
lines{end+1} = sprintf( ...
    ['N %d; normalized clean power %.6f; noise variance %.4g; ', ...
    'input MSE %.6f; input SNR %.3f dB; tolerance %.1e.'], ...
    numel(results.cleanSignal),results.fixture.normalizedPower, ...
    results.noiseVariance,results.inputMSE,results.inputSNR, ...
    results.logLikelihoodTolerance); %#ok<AGROW>
lines{end+1} = ''; %#ok<AGROW>
lines{end+1} = ['wavelet start    MSE_local  MSE_tree   rep_gain ', ...
    ' tree_gain align_adv  I_PC     C_global p_perm']; %#ok<AGROW>
rows = [results.entries{:}];
for index = 1:numel(rows)
    e = rows(index);
    lines{end+1} = sprintf( ...
        ['%-7s %-7s %.6f  %.6f  %.6f %+9.6f %+9.6f ', ...
        '%.6f %.6f %.4f'],e.wavelet,e.selectedStart,e.localMSE, ...
        e.fullTreeMSE,e.representationGain,e.treeMSEGain, ...
        e.alignmentAdvantage,e.stateMutualInformation, ...
        e.globalComplexity,e.permutationPValue); %#ok<AGROW>
end
s = results.summary;
lines{end+1} = ''; %#ok<AGROW>
lines{end+1} = sprintf('Minimum MSE: %.6f with %s.', ...
    s.oracleMSE,s.oracleWavelet); %#ok<AGROW>
lines{end+1} = sprintf('Minimum local MSE: %.6f with %s.', ...
    s.localOracleMSE,s.localOracleWavelet); %#ok<AGROW>
lines{end+1} = sprintf('Likelihood selects %s; MSE %.6f.', ...
    s.likelihoodWavelet,s.likelihoodMSE); %#ok<AGROW>
lines{end+1} = sprintf('Global complexity selects %s; MSE %.6f.', ...
    s.globalWavelet,s.globalMSE); %#ok<AGROW>
lines{end+1} = sprintf( ...
    'Parent-child information selects %s; MSE %.6f.', ...
    s.stateInformationWavelet,s.stateInformationMSE); %#ok<AGROW>
lines{end+1} = sprintf('Largest tree gain: %.6f with %s.', ...
    s.maximumTreeGain,s.maximumTreeGainWavelet); %#ok<AGROW>
lines{end+1} = ''; %#ok<AGROW>
lines{end+1} = sprintf( ...
    ['Spearman correlations: likelihood vs negative MSE %.4f; ', ...
    'global complexity vs negative MSE %.4f; identifiable ', ...
    'complexity vs negative MSE %.4f; parent-child information ', ...
    'vs negative MSE %.4f; parent-child information vs tree ', ...
    'gain %.4f.'],s.spearmanLikelihoodQuality, ...
    s.spearmanGlobalQuality,s.spearmanIdentifiableQuality, ...
    s.spearmanStateQuality,s.spearmanStateTreeGain); %#ok<AGROW>
text = sprintf('%s\n',lines{:});
end

function validate_checkpoint(progress,fixture,wavelets,startNames, ...
        noiseSeed,noiseVariance,permutationCount,tolerance)
required = {'version','signalName','signalLength','targetPower', ...
    'wavelets','startNames','noiseSeed','noiseVariance', ...
    'permutationCount','logLikelihoodTolerance','records','entries', ...
    'completed'};
valid = all(isfield(progress,required)) && progress.version == 1 && ...
    strcmp(progress.signalName,fixture.name) && ...
    progress.signalLength == fixture.signalLength && ...
    progress.targetPower == fixture.targetPower && ...
    isequal(progress.wavelets,wavelets) && ...
    isequal(progress.startNames,startNames) && ...
    progress.noiseSeed == noiseSeed && ...
    progress.noiseVariance == noiseVariance && ...
    progress.permutationCount == permutationCount && ...
    progress.logLikelihoodTolerance == tolerance;
if ~valid
    error('run_standard_1d_mechanism_pilot:CheckpointMismatch', ...
        ['The existing checkpoint belongs to another experiment. ', ...
        'Rename it before changing the design.']);
end
end

function validate_positive_integer(value,name)
if ~isscalar(value) || ~isfinite(value) || value < 1 || value ~= round(value)
    error('run_standard_1d_mechanism_pilot:PositiveInteger', ...
        '%s must be a positive integer.',name);
end
end

function value = signal_to_noise_ratio(signal,error)
value = 10*log10(sum(signal.^2)/max(sum(error.^2),realmin('double')));
end

function write_text_file(fileName,text)
fileIdentifier = fopen(fileName,'w');
if fileIdentifier < 0
    error('run_standard_1d_mechanism_pilot:OutputWrite', ...
        'Could not write %s.',fileName);
end
cleanup = onCleanup(@() fclose(fileIdentifier)); %#ok<NASGU>
fprintf(fileIdentifier,'%s',text);
end
