import React from 'react';

// A simple placeholder for an icon, you can replace this with actual SVG icons
const TechIcon = () => (
  <svg className="w-8 h-8 mb-3 text-teal-400" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"></path>
  </svg>
);

const About: React.FC = () => {
  return (
    <div className="min-h-screen bg-gray-900 text-gray-50 p-6 sm:p-8 md:p-12">
      <div className="max-w-5xl mx-auto bg-gradient-to-br from-gray-800 to-gray-900 p-8 rounded-xl shadow-2xl border border-gray-700">

        {/* --- Header --- */}
        <div className="text-center mb-10">
          <h1 className="text-5xl font-extrabold bg-clip-text text-transparent bg-gradient-to-r from-teal-400 to-blue-500 mb-2">
            Beyond the Pixels: The XmedFuse Initiative
          </h1>
          <p className="text-xl text-gray-400">
            Fusing Multimodal Medical Data for Superior Diagnostic Insight
          </p>
        </div>

        {/* --- Introduction --- */}
        <div className="space-y-6 text-lg text-gray-300 leading-relaxed border-t border-gray-700 pt-8">
          <p>
            Welcome to the home of <strong className="font-semibold text-gray-100">XmedFuse</strong>, a pioneering project designed to revolutionize medical diagnostics by moving beyond single-source data analysis. In modern medicine, a clinician's diagnosis is rarely based on just one piece of information. It's a synthesis of visual scans, patient history, and clinical metrics. Our project mirrors this holistic approach by creating a deep learning framework that intelligently combines medical imaging with tabular clinical data.
          </p>
          <p>
            Our mission is to build a system that sees the full picture—a model that doesn't just analyze pixels, but understands them within the rich context of patient information, leading to more accurate, robust, and trustworthy predictions.
          </p>
        </div>

        {/* --- Core Technology Section --- */}
        <div className="my-12">
          <h2 className="text-3xl font-bold text-gray-100 mb-6 border-b border-gray-700 pb-3">Our Architecture</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

            <div className="bg-gray-800/50 p-6 rounded-lg border border-gray-700 transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20">
              <TechIcon />
              <h3 className="text-2xl font-semibold text-teal-400 mb-2">Dual-Stream Intelligence</h3>
              <p className="text-gray-400">The framework operates on two parallel streams: a state-of-the-art <strong className="font-semibold text-gray-100">Convolutional Neural Network (CNN)</strong> digests complex patterns in medical images, while a robust <strong className="font-semibold text-gray-100">Multilayer Perceptron (MLP)</strong> extracts critical insights from clinical tabular data.</p>
            </div>

            <div className="bg-gray-800/50 p-6 rounded-lg border border-gray-700 transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20">
              <TechIcon />
              <h3 className="text-2xl font-semibold text-teal-400 mb-2">Cross-Modality Attention Fusion</h3>
              <p className="text-gray-400">This is our core innovation. We employ a <strong className="font-semibold text-gray-100">Cross-Modality Attention</strong> mechanism that allows the clinical data to "guide" the model, forcing it to pay closer attention to clinically relevant visual regions.</p>
            </div>

            <div className="bg-gray-800/50 p-6 rounded-lg border border-gray-700 col-span-1 md:col-span-2 transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20">
              <TechIcon />
              <h3 className="text-2xl font-semibold text-teal-400 mb-2">Mixture-of-Experts (MoE) Classifier</h3>
              <p className="text-gray-400">The final diagnosis is handled by a sophisticated <strong className="font-semibold text-gray-100">Mixture-of-Experts</strong> layer. This is a panel of specialized "expert" networks, and a dynamic gating mechanism learns to route each case to the most suitable expert for nuanced decision-making.</p>
            </div>
          </div>
        </div>

        {/* --- Team Section --- */}
        <div className="my-12">
          <h2 className="text-3xl font-bold text-gray-100 mb-6 border-b border-gray-700 pb-3">The Team</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6 text-center">

            <div className="bg-gray-800 p-6 rounded-lg transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20 border border-gray-700">
              <h3 className="text-xl font-semibold text-white">Vikas M Bharadwaj</h3>
              <p className="text-teal-400">Team Member</p>
            </div>

            <div className="bg-gray-800 p-6 rounded-lg transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20 border border-gray-700">
              <h3 className="text-xl font-semibold text-white">Niha Bilal</h3>
              <p className="text-teal-400">Team Member</p>
            </div>

            <div className="bg-gray-800 p-6 rounded-lg transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20 border border-gray-700">
              <h3 className="text-xl font-semibold text-white">NilMani Tiwari</h3>
              <p className="text-teal-400">Team Member</p>
            </div>

            <div className="bg-gray-800 p-6 rounded-lg transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20 border border-gray-700">
              <h3 className="text-xl font-semibold text-white">Hamza Bhat</h3>
              <p className="text-teal-400">Team Member</p>
            </div>

            <div className="bg-gray-800 p-6 rounded-lg transform transition-transform duration-300 hover:scale-105 hover:shadow-lg hover:shadow-teal-500/20 border border-gray-700 sm:col-span-2 lg:col-span-1 lg:col-start-2">
              <h3 className="text-xl font-semibold text-white">Ms Priya Narayan</h3>
              <p className="text-teal-400">Project Guide</p>
            </div>

          </div>
        </div>

      </div>
    </div>
  );
};

export default About;