import React, { useState, useEffect } from 'react';

// --- Type definition for the prediction result ---
interface PredictionResult {
  predicted_class: string;
  confidence: string;
  all_probabilities: {
    [key: string]: string;
  };
}

// --- Reusable Modal Component for displaying results, loading, or errors ---
const ResultModal: React.FC<{
  isOpen: boolean;
  onClose: () => void;
  result: PredictionResult | null;
  isLoading: boolean;
  error: string | null;
}> = ({ isOpen, onClose, result, isLoading, error }) => {
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  if (!isOpen) return null;

  // Find the highest probability for styling the bar chart
  const maxProbability = result ? Math.max(...Object.values(result.all_probabilities).map(p => parseFloat(p))) : 0;

  return (
    <div className="fixed inset-0 bg-black bg-opacity-60 z-50 flex items-center justify-center p-4">
      <div 
        className="bg-gray-800 rounded-xl shadow-2xl p-6 md:p-8 w-11/12 max-w-2xl transform transition-all"
        onClick={(e) => e.stopPropagation()} // Prevent closing when clicking inside the modal
      >
        <div className="flex justify-between items-center mb-4 border-b border-gray-700 pb-3">
            <h2 className="text-2xl font-bold text-white">Analysis Result</h2>
            <button onClick={onClose} className="text-gray-400 hover:text-white transition-colors">
                <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
            </button>
        </div>

        <div className="text-left">
          {isLoading && (
            <div className="flex flex-col items-center justify-center h-48">
              <div className="animate-spin rounded-full h-16 w-16 border-t-2 border-b-2 border-teal-500"></div>
              <p className="text-gray-300 mt-4">Analyzing, please wait...</p>
            </div>
          )}

          {error && (
            <div className="bg-red-900 border border-red-700 text-red-200 px-4 py-3 rounded-lg text-center">
              <strong className="font-bold">An Error Occurred</strong>
              <span className="block sm:inline mt-2 sm:mt-0"> {error}</span>
            </div>
          )}

          {result && (
            <div className="space-y-6">
              {/* Main Diagnosis */}
              <div className="bg-gray-900 p-4 rounded-lg text-center">
                <p className="text-sm text-teal-400 font-medium">Predicted Diagnosis</p>
                <p className="text-3xl font-bold text-white mt-1">{result.predicted_class}</p>
                <p className="text-lg text-gray-300 mt-1">Confidence: <span className="font-semibold text-teal-400">{result.confidence}</span></p>
              </div>

              {/* Full Probability Distribution */}
              <div>
                <h3 className="text-lg font-semibold text-gray-200 mb-3">Full Probability Distribution</h3>
                <ul className="space-y-3">
                  {Object.entries(result.all_probabilities).sort(([, a], [, b]) => parseFloat(b) - parseFloat(a)).map(([className, probability]) => {
                    const probValue = parseFloat(probability);
                    const isMax = probValue === maxProbability;

                    return (
                        <li key={className}>
                            <div className="flex justify-between items-center mb-1">
                                <span className={`text-sm font-medium ${isMax ? 'text-teal-400' : 'text-gray-300'}`}>{className}</span>
                                <span className={`text-sm font-semibold ${isMax ? 'text-teal-400' : 'text-gray-300'}`}>{probability}</span>
                            </div>
                            <div className="w-full bg-gray-700 rounded-full h-2.5">
                                <div
                                    className={`h-2.5 rounded-full ${isMax ? 'bg-teal-500' : 'bg-gray-500'}`}
                                    style={{ width: `${probValue}%` }}
                                ></div>
                            </div>
                        </li>
                    );
                  })}
                </ul>
              </div>
            </div>
          )}
        </div>

        <div className="mt-8 text-right">
          <button
            onClick={onClose}
            className="px-6 py-2 bg-teal-600 text-white font-semibold rounded-lg shadow-md hover:bg-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-500 focus:ring-opacity-75 transition-all"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};


// --- Main Skin Cancer Page Component ---
const SkinCancer: React.FC = () => {
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [age, setAge] = useState<number | ''>('');
  const [sex, setSex] = useState<string>('female');
  const [localization, setLocalization] = useState<string>('abdomen');

  // State for modal and API call
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [predictionResult, setPredictionResult] = useState<PredictionResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      setImage(file);
      if (imagePreview) {
        URL.revokeObjectURL(imagePreview);
      }
      setImagePreview(URL.createObjectURL(file));
    }
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!image) {
      setError("Please upload an image first.");
      setIsModalOpen(true);
      return;
    }

    // Reset previous state and open modal
    setPredictionResult(null);
    setError(null);
    setIsLoading(true);
    setIsModalOpen(true);

    const formData = new FormData();
    formData.append('image', image);
    formData.append('age', age.toString());
    formData.append('sex', sex);
    formData.append('localization', localization);

    try {
      const response = await fetch('http://localhost:5001/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ error: 'An unknown server error occurred.' }));
        throw new Error(errorData.error || `Server responded with status: ${response.status}`);
      }

      const data: PredictionResult = await response.json();
      setPredictionResult(data);

    } catch (err: any) {
      setError(err.message || 'Failed to connect to the backend server. Please ensure it is running.');
    } finally {
      setIsLoading(false);
    }
  };

  const sexOptions = ['female', 'male', 'unknown'];
  const localizationOptions = [
    'abdomen', 'acral', 'back', 'chest', 'ear', 'face', 'foot',
    'genital', 'hand', 'lower extremity', 'neck', 'scalp',
    'trunk', 'unknown', 'upper extremity'
  ];

  return (
    <>
      <div className="min-h-screen flex items-center justify-center bg-gray-900 p-4">
        <div className="max-w-4xl w-full mx-auto bg-gradient-to-br from-gray-800 to-gray-900 p-6 md:p-8 rounded-2xl shadow-2xl border border-gray-700">

          <div className="text-center mb-8">
            <h1 className="text-4xl sm:text-5xl font-extrabold bg-clip-text text-transparent bg-gradient-to-r from-teal-400 to-blue-500 mb-2">
              XmedFuse Analysis
            </h1>
            <p className="text-gray-400 max-w-2xl mx-auto">
              Leverage the power of our multi-modal AI. By analyzing <strong className="font-semibold text-gray-200">both</strong> the visual features of the lesion and the provided clinical context, our model provides a comprehensive, data-driven diagnostic prediction.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-6 border-t border-gray-700 pt-8">

            <div>
              <label className="block text-sm font-medium text-gray-300 mb-2">
                1. Upload Lesion Image
              </label>
              <div className="mt-1 flex justify-center items-center px-6 pt-5 pb-6 border-2 border-gray-600 border-dashed rounded-md">
                <div className="space-y-1 text-center">
                  {imagePreview ? (
                      <img src={imagePreview} alt="Lesion preview" className="mx-auto h-32 w-32 object-cover rounded-md"/>
                  ) : (
                      <svg className="mx-auto h-12 w-12 text-gray-500" stroke="currentColor" fill="none" viewBox="0 0 48 48" aria-hidden="true">
                          <path d="M28 8H12a4 4 0 00-4 4v20m32-12v8m0 0v8a4 4 0 01-4 4H12a4 4 0 01-4-4v-4m32-4l-3.172-3.172a4 4 0 00-5.656 0L28 28M8 32l9.172-9.172a4 4 0 015.656 0L28 28m0 0l4 4m4-24h8m-4-4v8" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                  )}
                  <div className="flex text-sm text-gray-400 justify-center mt-2">
                    <label htmlFor="file-upload" className="relative cursor-pointer bg-gray-700 rounded-md font-medium text-teal-400 hover:text-teal-300 focus-within:outline-none focus-within:ring-2 focus-within:ring-offset-2 focus-within:ring-offset-gray-800 focus-within:ring-teal-500 px-3 py-1">
                      <span>{image ? "Change file" : "Upload a file"}</span>
                      <input id="file-upload" name="file-upload" type="file" className="sr-only" onChange={handleFileChange} accept=".jpg, .jpeg, .png" />
                    </label>
                  </div>
                  <p className="text-xs text-gray-500 mt-1">PNG, JPG, JPEG up to 10MB</p>
                  {image && <p className="text-sm text-green-400 mt-2 font-medium">Selected: {image.name}</p>}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                  <label htmlFor="patient-age" className="block text-sm font-medium text-gray-300">
                      2. Patient Age
                  </label>
                  <input
                      type="number"
                      id="patient-age"
                      value={age}
                      onChange={(e) => setAge(parseInt(e.target.value) || '')}
                      min="1"
                      max="120"
                      required
                      className="mt-1 block w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-md shadow-sm text-white placeholder-gray-400 focus:outline-none focus:ring-teal-500 focus:border-teal-500 sm:text-sm"
                      placeholder="e.g., 45"
                  />
              </div>

              <div>
                <label htmlFor="patient-sex" className="block text-sm font-medium text-gray-300">
                  3. Patient Sex
                </label>
                <select
                  id="patient-sex"
                  value={sex}
                  onChange={(e) => setSex(e.target.value)}
                  required
                  className="mt-1 block w-full pl-3 pr-10 py-2 text-base bg-gray-700 border-gray-600 text-white focus:outline-none focus:ring-teal-500 focus:border-teal-500 sm:text-sm rounded-md"
                >
                  {sexOptions.map(option => (
                    <option key={option} value={option}>{option.charAt(0).toUpperCase() + option.slice(1)}</option>
                  ))}
                </select>
              </div>
            </div>

            <div>
              <label htmlFor="lesion-location" className="block text-sm font-medium text-gray-300">
                4. Lesion Location
              </label>
              <select
                id="lesion-location"
                value={localization}
                onChange={(e) => setLocalization(e.target.value)}
                required
                className="mt-1 block w-full pl-3 pr-10 py-2 text-base bg-gray-700 border-gray-600 text-white focus:outline-none focus:ring-teal-500 focus:border-teal-500 sm:text-sm rounded-md"
              >
                {localizationOptions.map(option => (
                  <option key={option} value={option}>{option.charAt(0).toUpperCase() + option.slice(1)}</option>
                ))}
              </select>
            </div>

            <div>
              <button
                type="submit"
                disabled={isLoading}
                className="w-full flex justify-center items-center py-3 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-teal-600 hover:bg-teal-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-800 focus:ring-teal-500 disabled:bg-teal-400/50 disabled:cursor-not-allowed transition-all"
              >
                {isLoading ? (
                  <>
                    <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    Analyzing...
                  </>
                ) : 'Analyze Lesion'}
              </button>
            </div>
          </form>
        </div>
      </div>

      <ResultModal
        isOpen={isModalOpen}
        onClose={() => setIsModalOpen(false)}
        result={predictionResult}
        isLoading={isLoading}
        error={error}
      />
    </>
  );
};

export default SkinCancer;