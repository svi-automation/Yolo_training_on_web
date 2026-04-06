/**
 * Pipeline Step Manager
 * Renders the 5-step pipeline bar and manages step state
 */

const STEPS = [
  { id: 1, name: 'Import Images', desc: 'Upload dataset' },
  { id: 2, name: 'Annotate',      desc: 'LabelMe annotation' },
  { id: 3, name: 'Convert',       desc: 'To YOLO format' },
  { id: 4, name: 'Train YOLO',    desc: 'Model training' },
  { id: 5, name: 'Export',        desc: 'Deploy model' },
];

function renderPipeline(project) {
  const container = document.getElementById('pipeline-container');
  if (!container) return;

  // Determine step based on project state
  let activeStep = 1;
  if (project) {
    if (project.image_count > 0)    activeStep = 2;
    if (project.annotated_count > 0) activeStep = 3;
    if (project.status === 'training') activeStep = 4;
    if (project.status === 'done')     activeStep = 5;
  }

  const stepsHTML = STEPS.map(step => {
    const isDone   = step.id < activeStep;
    const isActive = step.id === activeStep;
    const cls = isDone ? 'done' : isActive ? 'active' : '';
    const num = isDone ? '✓' : step.id;

    // Desc with real data
    let desc = step.desc;
    if (project) {
      if (step.id === 1 && project.image_count)    desc = `${project.image_count} images`;
      if (step.id === 2 && project.annotated_count) desc = `${project.annotated_count}/${project.image_count} done`;
    }

    const pageMap = { 1:'images', 2:'annotate', 3:'annotate', 4:'train', 5:'export' };

    return `
      <div class="pipeline-step ${cls}" onclick="navigate('${pageMap[step.id]}')">
        <div class="step-num">${num}</div>
        <div class="step-info">
          <div class="step-name">${step.name}</div>
          <div class="step-desc">${desc}</div>
        </div>
      </div>`;
  }).join('');

  container.innerHTML = `<div class="pipeline">${stepsHTML}</div>`;
}
