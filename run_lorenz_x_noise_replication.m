function results = run_lorenz_x_noise_replication( ...
        replicateCount,blockIterations,maxNewBlocks)
%RUN_LORENZ_X_NOISE_REPLICATION Replicate the Lorenz x denoising pilot.
%   Five paired noise realizations are fitted by default. The checkpoint can
%   later be expanded to as many as twenty prespecified realizations. Each
%   wavelet receives a warm fit and an independent cold fit; both must meet
%   the 1e-7 likelihood tolerance before the higher-likelihood model is
%   evaluated. Twenty no-refit within-scale permutations measure whether
%   the observed parent-child alignment improves denoising.

if nargin < 1 || isempty(replicateCount)
    replicateCount = 5;
end
if nargin < 2 || isempty(blockIterations)
    blockIterations = 250;
end
if nargin < 3 || isempty(maxNewBlocks)
    maxNewBlocks = 40;
end
validate_positive_integer(replicateCount,'replicateCount');
validate_positive_integer(blockIterations,'blockIterations');
validate_positive_integer(maxNewBlocks,'maxNewBlocks');
if replicateCount > 20
    error('run_lorenz_x_noise_replication:ReplicateLimit', ...
        'This experiment has twenty prespecified noise seeds.');
end

requiredFunctions = {'wavedec','waverec','trainEM_t','hmt_estep', ...
    'evaluate_lorenz_denoising_model'};
missingFunctions = requiredFunctions(cellfun(@(name) ...
    exist(name,'file') ~= 2,requiredFunctions));
if ~isempty(missingFunctions)
    error('run_lorenz_x_noise_replication:MissingFiles', ...
        'Missing required MATLAB function(s): %s.', ...
        strjoin(missingFunctions,', '));
end
if exist('dwtmode','file') == 2
    dwtmode('per','nodisp');
end

runnerDirectory = fileparts(mfilename('fullpath'));
resultsDirectory = fullfile(runnerDirectory,'results');
referenceFile = fullfile(resultsDirectory, ...
    'lorenz_x_mechanism_continuation.mat');
if exist(referenceFile,'file') ~= 2
    error('run_lorenz_x_noise_replication:MissingReference', ...
        ['The targeted Lorenz x continuation result is missing. Run ', ...
        'run_lorenz_x_mechanism_continuation first.']);
end
loaded = load(referenceFile,'results');
reference = loaded.results;

wavelets = {'haar','db2','db4','sym3','dmey'};
referenceModels = extract_reference_models(reference,wavelets);
cleanSignal = double(reference.cleanSignal(:).');
noiseVariance = reference.noiseVariance;
signalLength = numel(cleanSignal);
levelCount = round(log2(signalLength));
if signalLength ~= 2^levelCount
    error('run_lorenz_x_noise_replication:SignalLength', ...
        'The clean Lorenz x signal length must be a power of two.');
end

allNoiseSeeds = 20261221:20261240;
noiseSeeds = allNoiseSeeds(1:replicateCount);
startNames = {'warm','cold'};
permutationCount = 20;
logLikelihoodTolerance = 1e-7;
baseName = 'lorenz_x_noise_replication';
checkpointFile = fullfile(resultsDirectory,[baseName,'_checkpoint_v1.mat']);
if exist(checkpointFile,'file') == 2
    saved = load(checkpointFile,'progress');
    progress = saved.progress;
    validate_checkpoint(progress,wavelets,noiseSeeds,startNames, ...
        noiseVariance,reference,permutationCount,logLikelihoodTolerance);
    if replicateCount > numel(progress.noiseSeeds)
        progress = expand_progress(progress,noiseSeeds);
        save(checkpointFile,'progress');
    end
else
    progress = initialize_progress(wavelets,noiseSeeds,startNames, ...
        noiseVariance,reference,permutationCount,logLikelihoodTolerance);
    save(checkpointFile,'progress');
end

fprintf('Lorenz x paired noise-realization replication\n');
fprintf('=============================================\n');
fprintf(['%d noise realizations; %d wavelets; warm and cold fits; ', ...
    'variance %.3f; tolerance %.1e.\n'],replicateCount,numel(wavelets), ...
    noiseVariance,logLikelihoodTolerance);
fprintf(['This call allows %d new blocks of at most %d EM ', ...
    'iterations.\n'],maxNewBlocks,blockIterations);
fprintf(['rep seed      wavelet start block block_iter total_iter ', ...
    'conv final_rel      logL/node\n']);

blocksUsed = 0;
stopRequested = false;
for replicateIndex = 1:replicateCount
    noiseSeed = noiseSeeds(replicateIndex);
    rng(noiseSeed,'twister');
    noisySignal = cleanSignal+sqrt(noiseVariance)*randn(size(cleanSignal));

    for waveletIndex = 1:numel(wavelets)
        waveletName = wavelets{waveletIndex};
        [coefficients,bookkeeping] = wavedec( ...
            noisySignal,levelCount,waveletName);
        coefficients = double(coefficients(:).');
        if numel(coefficients) ~= signalLength
            error('run_lorenz_x_noise_replication:CoefficientLength', ...
                'Wavelet %s returned an incompatible coefficient vector.', ...
                waveletName);
        end

        for startIndex = 1:numel(startNames)
            record = progress.records{replicateIndex,waveletIndex,startIndex};
            while ~record_converged(record) && blocksUsed < maxNewBlocks
                firstBlock = ~record.initialized;
                if firstBlock && startIndex == 1
                    initialModel = referenceModels{waveletIndex};
                    jitter = 0;
                    minimumIterations = 1;
                elseif firstBlock
                    initialModel = [];
                    jitter = 0.12;
                    minimumIterations = 30;
                else
                    initialModel = record.candidate.model;
                    jitter = 0;
                    minimumIterations = 1;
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
                    progress.records{replicateIndex,waveletIndex,startIndex} = ...
                        record;
                    save(checkpointFile,'progress');
                    error('run_lorenz_x_noise_replication:FitFailure', ...
                        'Fit failed for replicate %d, %s, %s: %s', ...
                        replicateIndex,waveletName,startNames{startIndex}, ...
                        candidate.errorMessage);
                end
                record.initialized = true;
                record.totalIterations = record.totalIterations+ ...
                    candidate.iterations;
                record.candidate = candidate;
                record.status = 'continuing';
                if candidate.converged
                    record.status = 'converged';
                end
                progress.records{replicateIndex,waveletIndex,startIndex} = ...
                    record;
                save(checkpointFile,'progress');
                fprintf(['%3d %-9d %-7s %-4s %5d %10d %10d   ', ...
                    '%d  %.3e %14.8f\n'],replicateIndex,noiseSeed, ...
                    waveletName,startNames{startIndex},record.blocks, ...
                    candidate.iterations,record.totalIterations, ...
                    candidate.converged, ...
                    final_relative_improvement(candidate.model.info), ...
                    candidate.logLikelihood/(signalLength-1));
            end
            if blocksUsed >= maxNewBlocks && ~record_converged(record)
                stopRequested = true;
                break;
            end
        end

        if all_cell_fits_converged(progress.records, ...
                replicateIndex,waveletIndex) && ...
                ~progress.completed(replicateIndex,waveletIndex)
            records = cell(1,numel(startNames));
            for startIndex = 1:numel(startNames)
                records{startIndex} = progress.records{ ...
                    replicateIndex,waveletIndex,startIndex};
            end
            selectedStart = select_fit(records);
            selectedRecord = records{selectedStart};
            permutationSeed = noiseSeed+900000+1000*waveletIndex;
            entry = evaluate_lorenz_denoising_model( ...
                selectedRecord.candidate.model,waveletName,coefficients, ...
                bookkeeping,cleanSignal,noisySignal,noiseVariance, ...
                permutationCount,permutationSeed);
            entry.replicate = replicateIndex;
            entry.noiseSeed = noiseSeed;
            entry.selectedStart = startNames{selectedStart};
            entry.selectedStartIndex = selectedStart;
            entry.selectedIterations = selectedRecord.totalIterations;
            entry.selectedBlocks = selectedRecord.blocks;
            entry.finalRelativeImprovement = ...
                final_relative_improvement( ...
                selectedRecord.candidate.model.info);
            entry.finalParameterChange = final_parameter_change( ...
                selectedRecord.candidate.model.info);
            entry.alignmentAdvantage = entry.treeMSEGain- ...
                entry.permutedTreeGainMean;
            entry.gainIdentityError = abs(entry.totalMSEGain- ...
                (entry.representationGain+entry.treeMSEGain));
            if entry.gainIdentityError > 1e-12
                error('run_lorenz_x_noise_replication:GainIdentity', ...
                    'The denoising-gain identity failed for %s.', ...
                    waveletName);
            end
            progress.entries{replicateIndex,waveletIndex} = entry;
            progress.completed(replicateIndex,waveletIndex) = true;
            save(checkpointFile,'progress');
        end

        if stopRequested
            break;
        end
    end
    if stopRequested
        break;
    end
end

scopeProgress = subset_progress(progress,replicateCount);
[completedCells,convergedFits,totalCells,totalFits] = ...
    progress_counts(scopeProgress);
fprintf('\nProgress: %d/%d wavelet-replicate cells complete; ', ...
    completedCells,totalCells);
fprintf('%d/%d individual fits converged.\n',convergedFits,totalFits);

fiveSeedReady = replicateCount >= 5 && ...
    all(all(progress.completed(1:5,:)));
if fiveSeedReady
    fiveSeedProgress = subset_progress(progress,5);
    fiveSeedResults = assemble_results(fiveSeedProgress,reference, ...
        cleanSignal,wavelets,noiseSeeds(1:5),startNames,referenceFile, ...
        permutationCount,logLikelihoodTolerance);
    fiveSeedBase = sprintf('%s_n5',baseName);
    save_results_file(fullfile(resultsDirectory, ...
        [fiveSeedBase,'.mat']),fiveSeedResults);
    write_outputs(resultsDirectory,fiveSeedBase,fiveSeedResults);
    fiveSeedReport = format_report(fiveSeedResults);
    write_text_file(fullfile(resultsDirectory, ...
        [fiveSeedBase,'_report.txt']),fiveSeedReport);
    fprintf(['Five-seed outputs are complete and saved with prefix ', ...
        '%s.\n'],fiveSeedBase);
end

if completedCells < totalCells
    results = struct();
    results.complete = false;
    results.completedCells = completedCells;
    results.totalCells = totalCells;
    results.convergedFits = convergedFits;
    results.totalFits = totalFits;
    results.blocksUsedThisCall = blocksUsed;
    results.checkpointFile = checkpointFile;
    results.fiveSeedComplete = fiveSeedReady;
    fprintf(['Run paused normally after %d new blocks. Call ', ...
        'run_lorenz_x_noise_replication(%d) again to continue.\n'], ...
        blocksUsed,replicateCount);
    return;
end

results = assemble_results(scopeProgress,reference,cleanSignal,wavelets, ...
    noiseSeeds,startNames,referenceFile,permutationCount, ...
    logLikelihoodTolerance);
outputBase = sprintf('%s_n%d',baseName,replicateCount);
save(fullfile(resultsDirectory,[outputBase,'.mat']),'results');
write_outputs(resultsDirectory,outputBase,results);
reportText = format_report(results);
fprintf('\n%s',reportText);
write_text_file(fullfile(resultsDirectory,[outputBase,'_report.txt']), ...
    reportText);
end

function models = extract_reference_models(reference,wavelets)
required = {'version','fixture','cleanSignal','noiseVariance', ...
    'wavelets','entries'};
if ~all(isfield(reference,required))
    error('run_lorenz_x_noise_replication:ReferenceFields', ...
        'The Lorenz x continuation file is incompatible.');
end
models = cell(1,numel(wavelets));
for index = 1:numel(wavelets)
    referenceIndex = find(strcmp(reference.wavelets,wavelets{index}),1);
    if isempty(referenceIndex)
        error('run_lorenz_x_noise_replication:ReferenceWavelet', ...
            'The reference does not contain %s.',wavelets{index});
    end
    entry = reference.entries{referenceIndex};
    if ~isfield(entry,'model') || isempty(entry.model) || ...
            any(abs(entry.model.MU(:)) > 1e-12)
        error('run_lorenz_x_noise_replication:ReferenceModel', ...
            'The %s reference model is missing or not zero mean.', ...
            wavelets{index});
    end
    if ~isfield(entry,'finalRelativeImprovement') || ...
            entry.finalRelativeImprovement > 1e-7
        error('run_lorenz_x_noise_replication:ReferenceTolerance', ...
            'The %s reference does not satisfy the 1e-7 tolerance.', ...
            wavelets{index});
    end
    models{index} = entry.model;
end
end

function progress = initialize_progress(wavelets,noiseSeeds,startNames, ...
        noiseVariance,reference,permutationCount,tolerance)
progress = struct();
progress.version = 1;
progress.wavelets = wavelets;
progress.noiseSeeds = noiseSeeds;
progress.startNames = startNames;
progress.noiseVariance = noiseVariance;
progress.referenceVersion = reference.version;
progress.fixtureVersion = reference.fixture.version;
progress.referenceNoiseSeed = reference.noiseSeed;
progress.permutationCount = permutationCount;
progress.logLikelihoodTolerance = tolerance;
progress.records = cell(numel(noiseSeeds),numel(wavelets),numel(startNames));
progress.entries = cell(numel(noiseSeeds),numel(wavelets));
progress.completed = false(numel(noiseSeeds),numel(wavelets));
progress = initialize_record_range(progress,1,numel(noiseSeeds));
end

function progress = expand_progress(progress,noiseSeeds)
oldCount = numel(progress.noiseSeeds);
newCount = numel(noiseSeeds);
if newCount <= oldCount || ...
        ~isequal(progress.noiseSeeds,noiseSeeds(1:oldCount))
    error('run_lorenz_x_noise_replication:SeedExpansion', ...
        'The requested seeds do not extend the saved sequence.');
end
oldRecords = progress.records;
oldEntries = progress.entries;
oldCompleted = progress.completed;
progress.records = cell(newCount,numel(progress.wavelets), ...
    numel(progress.startNames));
progress.entries = cell(newCount,numel(progress.wavelets));
progress.completed = false(newCount,numel(progress.wavelets));
progress.records(1:oldCount,:,:) = oldRecords;
progress.entries(1:oldCount,:) = oldEntries;
progress.completed(1:oldCount,:) = oldCompleted;
progress.noiseSeeds = noiseSeeds;
progress = initialize_record_range(progress,oldCount+1,newCount);
end

function prefix = subset_progress(progress,replicateCount)
prefix = progress;
prefix.noiseSeeds = progress.noiseSeeds(1:replicateCount);
prefix.records = progress.records(1:replicateCount,:,:);
prefix.entries = progress.entries(1:replicateCount,:);
prefix.completed = progress.completed(1:replicateCount,:);
end

function progress = initialize_record_range(progress,firstReplicate,lastReplicate)
for replicateIndex = firstReplicate:lastReplicate
    for waveletIndex = 1:numel(progress.wavelets)
        for startIndex = 1:numel(progress.startNames)
            progress.records{replicateIndex,waveletIndex,startIndex} = ...
                record_template(progress.startNames{startIndex});
        end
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

function value = all_cell_fits_converged(records,replicateIndex,waveletIndex)
value = true;
for startIndex = 1:size(records,3)
    if ~record_converged(records{replicateIndex,waveletIndex,startIndex})
        value = false;
        return;
    end
end
end

function selected = select_fit(records)
values = NaN(1,numel(records));
for index = 1:numel(records)
    if ~record_converged(records{index})
        error('run_lorenz_x_noise_replication:UnconvergedSelection', ...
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

function [completedCells,convergedFits,totalCells,totalFits] = ...
        progress_counts(progress)
completedCells = sum(progress.completed(:));
totalCells = numel(progress.completed);
convergedFits = 0;
totalFits = numel(progress.records);
for index = 1:numel(progress.records)
    if record_converged(progress.records{index})
        convergedFits = convergedFits+1;
    end
end
end

function results = assemble_results(progress,reference,cleanSignal, ...
        wavelets,noiseSeeds,startNames,referenceFile,permutationCount,tolerance)
results = struct();
results.version = 1;
results.description = 'Lorenz x paired noise-realization replication';
results.referenceFile = referenceFile;
results.fixture = reference.fixture;
results.cleanSignal = cleanSignal;
results.noiseVariance = progress.noiseVariance;
results.wavelets = wavelets;
results.noiseSeeds = noiseSeeds;
results.startNames = startNames;
results.permutationCount = permutationCount;
results.logLikelihoodTolerance = tolerance;
results.records = progress.records;
results.entries = progress.entries;
results.replicates = summarize_replicates( ...
    results.entries,wavelets,noiseSeeds);
results.waveletSummary = summarize_wavelets( ...
    results.entries,results.replicates,wavelets);
results.meanCorrelations = summarize_correlations(results.entries,wavelets);
end

function summaries = summarize_replicates(entries,wavelets,noiseSeeds)
replicateCount = numel(noiseSeeds);
summaries = struct([]);
for replicateIndex = 1:replicateCount
    mse = NaN(1,numel(wavelets));
    localMSE = NaN(1,numel(wavelets));
    logLikelihood = NaN(1,numel(wavelets));
    globalComplexity = NaN(1,numel(wavelets));
    stateInformation = NaN(1,numel(wavelets));
    treeGain = NaN(1,numel(wavelets));
    for waveletIndex = 1:numel(wavelets)
        entry = entries{replicateIndex,waveletIndex};
        mse(waveletIndex) = entry.fullTreeMSE;
        localMSE(waveletIndex) = entry.localMSE;
        logLikelihood(waveletIndex) = entry.logLikelihoodPerNode;
        globalComplexity(waveletIndex) = entry.globalComplexity;
        stateInformation(waveletIndex) = entry.stateMutualInformation;
        treeGain(waveletIndex) = entry.treeMSEGain;
    end
    [oracleMSE,oracleIndex] = min(mse);
    [localOracleMSE,localOracleIndex] = min(localMSE);
    [~,likelihoodIndex] = max(logLikelihood);
    [~,globalIndex] = max(globalComplexity);
    [~,stateIndex] = max(stateInformation);
    [~,treeIndex] = max(treeGain);
    s = struct();
    s.replicate = replicateIndex;
    s.noiseSeed = noiseSeeds(replicateIndex);
    s.inputMSE = entries{replicateIndex,1}.inputMSE;
    s.oracleWavelet = wavelets{oracleIndex};
    s.oracleMSE = oracleMSE;
    s.localOracleWavelet = wavelets{localOracleIndex};
    s.localOracleMSE = localOracleMSE;
    s.likelihoodWavelet = wavelets{likelihoodIndex};
    s.likelihoodMSE = mse(likelihoodIndex);
    s.likelihoodRegret = mse(likelihoodIndex)-oracleMSE;
    s.likelihoodHit = likelihoodIndex == oracleIndex;
    s.globalWavelet = wavelets{globalIndex};
    s.globalMSE = mse(globalIndex);
    s.globalRegret = mse(globalIndex)-oracleMSE;
    s.globalHit = globalIndex == oracleIndex;
    s.stateInformationWavelet = wavelets{stateIndex};
    s.stateInformationMSE = mse(stateIndex);
    s.stateInformationRegret = mse(stateIndex)-oracleMSE;
    s.stateInformationHit = stateIndex == oracleIndex;
    s.maximumTreeGainWavelet = wavelets{treeIndex};
    s.maximumTreeGain = treeGain(treeIndex);
    if replicateIndex == 1
        summaries = repmat(s,1,replicateCount);
    else
        summaries(replicateIndex) = s;
    end
end
end

function summary = summarize_wavelets(entries,replicates,wavelets)
replicateCount = size(entries,1);
summary = struct([]);
for waveletIndex = 1:numel(wavelets)
    mse = NaN(1,replicateCount);
    localMSE = NaN(1,replicateCount);
    representationGain = NaN(1,replicateCount);
    treeGain = NaN(1,replicateCount);
    alignmentAdvantage = NaN(1,replicateCount);
    stateInformation = NaN(1,replicateCount);
    globalComplexity = NaN(1,replicateCount);
    identifiableComplexity = NaN(1,replicateCount);
    logLikelihood = NaN(1,replicateCount);
    permutationP = NaN(1,replicateCount);
    warmSelected = 0;
    for replicateIndex = 1:replicateCount
        entry = entries{replicateIndex,waveletIndex};
        mse(replicateIndex) = entry.fullTreeMSE;
        localMSE(replicateIndex) = entry.localMSE;
        representationGain(replicateIndex) = entry.representationGain;
        treeGain(replicateIndex) = entry.treeMSEGain;
        alignmentAdvantage(replicateIndex) = entry.alignmentAdvantage;
        stateInformation(replicateIndex) = entry.stateMutualInformation;
        globalComplexity(replicateIndex) = entry.globalComplexity;
        identifiableComplexity(replicateIndex) = ...
            entry.identifiableComplexity;
        logLikelihood(replicateIndex) = entry.logLikelihoodPerNode;
        permutationP(replicateIndex) = entry.permutationPValue;
        warmSelected = warmSelected+strcmp(entry.selectedStart,'warm');
    end
    s = struct();
    s.wavelet = wavelets{waveletIndex};
    s.meanMSE = mean(mse);
    s.standardDeviationMSE = std(mse,0);
    s.meanLocalMSE = mean(localMSE);
    s.meanRepresentationGain = mean(representationGain);
    s.meanTreeGain = mean(treeGain);
    s.standardDeviationTreeGain = std(treeGain,0);
    s.meanAlignmentAdvantage = mean(alignmentAdvantage);
    s.standardDeviationAlignmentAdvantage = std(alignmentAdvantage,0);
    s.positiveTreeGainCount = sum(treeGain > 0);
    s.positiveAlignmentAdvantageCount = sum(alignmentAdvantage > 0);
    s.permutationPAtMost005Count = sum(permutationP <= 0.05);
    s.meanStateMutualInformation = mean(stateInformation);
    s.meanGlobalComplexity = mean(globalComplexity);
    s.meanIdentifiableComplexity = mean(identifiableComplexity);
    s.meanLogLikelihoodPerNode = mean(logLikelihood);
    s.oracleCount = sum(strcmp( ...
        {replicates.oracleWavelet},wavelets{waveletIndex}));
    s.localOracleCount = sum(strcmp( ...
        {replicates.localOracleWavelet},wavelets{waveletIndex}));
    s.likelihoodSelectionCount = sum(strcmp( ...
        {replicates.likelihoodWavelet},wavelets{waveletIndex}));
    s.globalSelectionCount = sum(strcmp( ...
        {replicates.globalWavelet},wavelets{waveletIndex}));
    s.stateInformationSelectionCount = sum(strcmp( ...
        {replicates.stateInformationWavelet},wavelets{waveletIndex}));
    s.warmSelectionCount = warmSelected;
    if waveletIndex == 1
        summary = repmat(s,1,numel(wavelets));
    else
        summary(waveletIndex) = s;
    end
end
end

function summary = summarize_correlations(entries,wavelets)
replicateCount = size(entries,1);
globalQuality = NaN(1,replicateCount);
likelihoodQuality = NaN(1,replicateCount);
stateQuality = NaN(1,replicateCount);
stateTreeGain = NaN(1,replicateCount);
for replicateIndex = 1:replicateCount
    mse = NaN(1,numel(wavelets));
    globalComplexity = NaN(1,numel(wavelets));
    logLikelihood = NaN(1,numel(wavelets));
    stateInformation = NaN(1,numel(wavelets));
    treeGain = NaN(1,numel(wavelets));
    for waveletIndex = 1:numel(wavelets)
        entry = entries{replicateIndex,waveletIndex};
        mse(waveletIndex) = entry.fullTreeMSE;
        globalComplexity(waveletIndex) = entry.globalComplexity;
        logLikelihood(waveletIndex) = entry.logLikelihoodPerNode;
        stateInformation(waveletIndex) = entry.stateMutualInformation;
        treeGain(waveletIndex) = entry.treeMSEGain;
    end
    globalQuality(replicateIndex) = ...
        spearman_correlation(globalComplexity,-mse);
    likelihoodQuality(replicateIndex) = ...
        spearman_correlation(logLikelihood,-mse);
    stateQuality(replicateIndex) = ...
        spearman_correlation(stateInformation,-mse);
    stateTreeGain(replicateIndex) = ...
        spearman_correlation(stateInformation,treeGain);
end
summary = struct();
summary.globalQualityByReplicate = globalQuality;
summary.likelihoodQualityByReplicate = likelihoodQuality;
summary.stateQualityByReplicate = stateQuality;
summary.stateTreeGainByReplicate = stateTreeGain;
summary.meanGlobalQuality = mean(globalQuality);
summary.meanLikelihoodQuality = mean(likelihoodQuality);
summary.meanStateQuality = mean(stateQuality);
summary.meanStateTreeGain = mean(stateTreeGain);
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
write_result_csv(directory,baseName,results);
write_permutation_csv(directory,baseName,results);
writetable(struct2table(results.replicates), ...
    fullfile(directory,[baseName,'_replicates.csv']));
writetable(struct2table(results.waveletSummary), ...
    fullfile(directory,[baseName,'_wavelets.csv']));
end

function save_results_file(fileName,results)
save(fileName,'results');
end

function write_attempt_csv(directory,baseName,results)
rowCount = numel(results.noiseSeeds)*numel(results.wavelets)* ...
    numel(results.startNames);
replicate = zeros(rowCount,1);
noiseSeed = zeros(rowCount,1);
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
for replicateIndex = 1:numel(results.noiseSeeds)
    for waveletIndex = 1:numel(results.wavelets)
        for startIndex = 1:numel(results.startNames)
            row = row+1;
            record = results.records{replicateIndex,waveletIndex,startIndex};
            replicate(row) = replicateIndex;
            noiseSeed(row) = results.noiseSeeds(replicateIndex);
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
end
T = table(replicate,noiseSeed,wavelet,start,blocks,totalIterations, ...
    converged,logLikelihoodPerNode,finalRelativeImprovement, ...
    finalParameterChange);
writetable(T,fullfile(directory,[baseName,'_attempts.csv']));
end

function write_result_csv(directory,baseName,results)
rowCount = numel(results.noiseSeeds)*numel(results.wavelets);
replicate = zeros(rowCount,1);
noiseSeed = zeros(rowCount,1);
wavelet = cell(rowCount,1);
selectedStart = cell(rowCount,1);
selectedIterations = zeros(rowCount,1);
inputMSE = zeros(rowCount,1);
logLikelihoodPerNode = zeros(rowCount,1);
globalComplexity = zeros(rowCount,1);
identifiableComplexity = zeros(rowCount,1);
klInformation = zeros(rowCount,1);
stateInformation = zeros(rowCount,1);
localMSE = zeros(rowCount,1);
fullTreeMSE = zeros(rowCount,1);
representationGain = zeros(rowCount,1);
treeGain = zeros(rowCount,1);
totalGain = zeros(rowCount,1);
treeGainFraction = zeros(rowCount,1);
permutedTreeGainMean = zeros(rowCount,1);
alignmentAdvantage = zeros(rowCount,1);
permutationPValue = zeros(rowCount,1);
finalRelativeImprovement = zeros(rowCount,1);
gainIdentityError = zeros(rowCount,1);
row = 0;
for replicateIndex = 1:numel(results.noiseSeeds)
    for waveletIndex = 1:numel(results.wavelets)
        row = row+1;
        entry = results.entries{replicateIndex,waveletIndex};
        replicate(row) = replicateIndex;
        noiseSeed(row) = entry.noiseSeed;
        wavelet{row} = entry.wavelet;
        selectedStart{row} = entry.selectedStart;
        selectedIterations(row) = entry.selectedIterations;
        inputMSE(row) = entry.inputMSE;
        logLikelihoodPerNode(row) = entry.logLikelihoodPerNode;
        globalComplexity(row) = entry.globalComplexity;
        identifiableComplexity(row) = entry.identifiableComplexity;
        klInformation(row) = entry.klInformation;
        stateInformation(row) = entry.stateMutualInformation;
        localMSE(row) = entry.localMSE;
        fullTreeMSE(row) = entry.fullTreeMSE;
        representationGain(row) = entry.representationGain;
        treeGain(row) = entry.treeMSEGain;
        totalGain(row) = entry.totalMSEGain;
        treeGainFraction(row) = entry.treeGainFraction;
        permutedTreeGainMean(row) = entry.permutedTreeGainMean;
        alignmentAdvantage(row) = entry.alignmentAdvantage;
        permutationPValue(row) = entry.permutationPValue;
        finalRelativeImprovement(row) = ...
            entry.finalRelativeImprovement;
        gainIdentityError(row) = entry.gainIdentityError;
    end
end
T = table(replicate,noiseSeed,wavelet,selectedStart, ...
    selectedIterations,inputMSE,logLikelihoodPerNode,globalComplexity, ...
    identifiableComplexity,klInformation,stateInformation,localMSE, ...
    fullTreeMSE,representationGain,treeGain,totalGain,treeGainFraction, ...
    permutedTreeGainMean,alignmentAdvantage,permutationPValue, ...
    finalRelativeImprovement,gainIdentityError);
writetable(T,fullfile(directory,[baseName,'_results.csv']));
end

function write_permutation_csv(directory,baseName,results)
rowCount = numel(results.noiseSeeds)*numel(results.wavelets)* ...
    results.permutationCount;
replicate = zeros(rowCount,1);
noiseSeed = zeros(rowCount,1);
wavelet = cell(rowCount,1);
permutation = zeros(rowCount,1);
alignedTreeGain = zeros(rowCount,1);
permutedTreeGain = zeros(rowCount,1);
alignmentAdvantage = zeros(rowCount,1);
row = 0;
for replicateIndex = 1:numel(results.noiseSeeds)
    for waveletIndex = 1:numel(results.wavelets)
        entry = results.entries{replicateIndex,waveletIndex};
        for permutationIndex = 1:results.permutationCount
            row = row+1;
            replicate(row) = replicateIndex;
            noiseSeed(row) = entry.noiseSeed;
            wavelet{row} = entry.wavelet;
            permutation(row) = permutationIndex;
            alignedTreeGain(row) = entry.treeMSEGain;
            permutedTreeGain(row) = ...
                entry.permutedTreeMSEGain(permutationIndex);
            alignmentAdvantage(row) = entry.treeMSEGain- ...
                entry.permutedTreeMSEGain(permutationIndex);
        end
    end
end
T = table(replicate,noiseSeed,wavelet,permutation,alignedTreeGain, ...
    permutedTreeGain,alignmentAdvantage);
writetable(T,fullfile(directory,[baseName,'_permutations.csv']));
end

function text = format_report(results)
lines = {};
lines{end+1} = 'Lorenz x paired noise-realization replication'; %#ok<AGROW>
lines{end+1} = '---------------------------------------------'; %#ok<AGROW>
lines{end+1} = sprintf( ...
    ['%d paired noise realizations; variance %.4g; five wavelets; ', ...
    'two fits per cell; tolerance %.1e; %d permutations.'], ...
    numel(results.noiseSeeds),results.noiseVariance, ...
    results.logLikelihoodTolerance,results.permutationCount); %#ok<AGROW>
lines{end+1} = ''; %#ok<AGROW>
lines{end+1} = 'Mean results by wavelet:'; %#ok<AGROW>
for index = 1:numel(results.waveletSummary)
    s = results.waveletSummary(index);
    lines{end+1} = sprintf( ...
        ['  %-5s MSE %.6f (SD %.6f); local MSE %.6f; ', ...
        'representation gain %.6f; tree gain %+.6f; ', ...
        'alignment advantage %+.6f; oracle %d/%d.'], ...
        s.wavelet,s.meanMSE,s.standardDeviationMSE,s.meanLocalMSE, ...
        s.meanRepresentationGain,s.meanTreeGain, ...
        s.meanAlignmentAdvantage,s.oracleCount, ...
        numel(results.noiseSeeds)); %#ok<AGROW>
end
lines{end+1} = ''; %#ok<AGROW>
globalHits = sum([results.replicates.globalHit]);
stateHits = sum([results.replicates.stateInformationHit]);
likelihoodHits = sum([results.replicates.likelihoodHit]);
lines{end+1} = sprintf( ...
    'Likelihood selected the oracle in %d/%d realizations.', ...
    likelihoodHits,numel(results.noiseSeeds)); %#ok<AGROW>
lines{end+1} = sprintf( ...
    'Global complexity selected the oracle in %d/%d realizations.', ...
    globalHits,numel(results.noiseSeeds)); %#ok<AGROW>
lines{end+1} = sprintf( ...
    ['Parent-child information selected the oracle in %d/%d ', ...
    'realizations.'],stateHits,numel(results.noiseSeeds)); %#ok<AGROW>
lines{end+1} = sprintf( ...
    ['Mean within-realization Spearman correlation: likelihood vs ', ...
    'negative MSE %.4f; global complexity vs negative MSE %.4f; ', ...
    'parent-child information vs negative MSE %.4f; parent-child ', ...
    'information vs tree gain %.4f.'], ...
    results.meanCorrelations.meanLikelihoodQuality, ...
    results.meanCorrelations.meanGlobalQuality, ...
    results.meanCorrelations.meanStateQuality, ...
    results.meanCorrelations.meanStateTreeGain); %#ok<AGROW>
lines{end+1} = ''; %#ok<AGROW>
lines{end+1} = ['The checkpoint can be expanded by calling ', ...
    'run_lorenz_x_noise_replication(20).']; %#ok<AGROW>
text = sprintf('%s\n',lines{:});
end

function validate_checkpoint(progress,wavelets,requestedSeeds,startNames, ...
        noiseVariance,reference,permutationCount,tolerance)
required = {'version','wavelets','noiseSeeds','startNames', ...
    'noiseVariance','referenceVersion','fixtureVersion', ...
    'referenceNoiseSeed','permutationCount','logLikelihoodTolerance', ...
    'records','entries','completed'};
valid = all(isfield(progress,required)) && progress.version == 1 && ...
    isequal(progress.wavelets,wavelets) && ...
    isequal(progress.startNames,startNames) && ...
    progress.noiseVariance == noiseVariance && ...
    progress.referenceVersion == reference.version && ...
    progress.fixtureVersion == reference.fixture.version && ...
    progress.referenceNoiseSeed == reference.noiseSeed && ...
    progress.permutationCount == permutationCount && ...
    progress.logLikelihoodTolerance == tolerance && ...
    seed_prefix_matches(progress.noiseSeeds,requestedSeeds);
if ~valid
    error('run_lorenz_x_noise_replication:CheckpointMismatch', ...
        ['The existing x-replication checkpoint belongs to another ', ...
        'experiment. Rename it before changing the design.']);
end
end

function value = seed_prefix_matches(savedSeeds,requestedSeeds)
commonCount = min(numel(savedSeeds),numel(requestedSeeds));
value = isequal(savedSeeds(1:commonCount), ...
    requestedSeeds(1:commonCount));
end

function validate_positive_integer(value,name)
if ~isscalar(value) || ~isfinite(value) || value < 1 || value ~= round(value)
    error('run_lorenz_x_noise_replication:PositiveInteger', ...
        '%s must be a positive integer.',name);
end
end

function write_text_file(fileName,text)
fileIdentifier = fopen(fileName,'w');
if fileIdentifier < 0
    error('run_lorenz_x_noise_replication:OutputWrite', ...
        'Could not write %s.',fileName);
end
cleanup = onCleanup(@() fclose(fileIdentifier)); %#ok<NASGU>
fprintf(fileIdentifier,'%s',text);
end
